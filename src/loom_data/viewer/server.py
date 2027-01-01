"""Local viewer for the exported dataset contract."""

import argparse
from bisect import bisect_right
from functools import lru_cache
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from fractions import Fraction
import os
import re
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from loom_data.catalog import Catalog
from loom_data.contract import STATE_NAMES, STATE_SLICES, Dataset, frame_times, is_pose
from loom_data.viewer.pairs import PairBrowser

HERE = Path(__file__).resolve().parent
EPISODE_PAGE_SIZE = 100
MAX_EPISODE_PAGE_SIZE = 200


class EpisodeIndex:
    """Episode lookup of one exported dataset; the export tree is only read."""

    def __init__(self, root):
        self.dataset = Dataset(root)
        self.by_id = {episode['episode_id']: episode for episode in self.dataset.episodes}
        self.total = len(self.by_id)

    def page(self, query):
        offset, limit = episode_page_bounds(query)
        ids = [e['episode_id'] for e in self.dataset.episodes[offset:offset + limit]]
        return {'episodes': ids, 'goals': [self.goal(eid) for eid in ids],
                'total': self.total, 'offset': offset, 'limit': limit}

    def goal(self, eid):
        return next((r['text'] for r in self.dataset.annotations.get(eid) if r['type'] == 'task'), None)

    def resolve(self, key):
        return self, self.record(key)

    def record(self, episode_id):
        return self.by_id[episode_id]

    def episode_id_at(self, episode_index):
        episodes = self.dataset.episodes
        return episodes[episode_index]['episode_id'] if 0 <= episode_index < len(episodes) else None

    def close(self):
        pass


class LayoutBrowser:
    """Page across layouts by source, opening only layouts touched by a request."""

    def __init__(self, path):
        self.catalog = Catalog(path)
        self.sources = {}
        self.ends = {}
        self.starts = {}
        for storage in self.catalog.trajectories:
            source, key = storage.source, storage.storage_id
            self.starts[key] = self.sources.get(source, 0)
            self.sources[source] = self.starts[key] + len(storage.ids)
            self.ends.setdefault(source, []).append((self.sources[source], key))
        if not self.sources:
            raise ValueError('Catalog contains no trajectories')
        self.open = lru_cache(maxsize=32)(self._open)

    def _open(self, key):
        storage = self.catalog.storages[key]
        index = EpisodeIndex(storage.path)
        index.global_ids = storage.align_episodes(index.dataset.episodes)
        return index

    def page(self, query):
        offset, limit = episode_page_bounds(query)
        source = query.get('source', [next(iter(self.sources))])[0]
        if 'id' in query:
            key = int(query['id'][0])
            storage, eid = self.catalog.resolve(key)
            i = storage.storage_id
            source = storage.source
            position = self.starts[i] + self.open(i).record(eid)['episode_index']
            offset = position - position % limit
        ends = self.ends[source]
        cursor = bisect_right(ends, offset, key=lambda item: item[0])
        ids, goals = [], []
        while cursor < len(ends) and len(ids) < limit:
            end, i = ends[cursor]
            index = self.open(i)
            start = max(0, offset - (end - index.total))
            for episode in index.dataset.episodes[start:start + limit - len(ids)]:
                eid = episode['episode_id']
                ids.append(str(index.global_ids[episode['episode_index']]))
                goals.append(index.goal(eid))
            cursor += 1
        return {'sources': self.sources, 'source': source, 'episodes': ids, 'goals': goals,
                'total': self.sources[source], 'offset': offset, 'limit': limit}

    def resolve(self, key):
        storage, eid = self.catalog.resolve(int(key))
        if storage.type != 'trajectory':
            raise ValueError('The viewer requires a trajectory')
        return self.open(storage.storage_id).resolve(eid)

    def close(self):
        self.open.cache_clear()


def episode_page_bounds(query):
    offset = int(query.get('offset', ['0'])[0])
    limit = int(query.get('limit', [str(EPISODE_PAGE_SIZE)])[0])
    if offset < 0 or not 1 <= limit <= MAX_EPISODE_PAGE_SIZE:
        raise ValueError('Invalid episode page offset or limit')
    return offset, limit


def read_anomalies(root, path, episode_id_at=None):
    """Resolve the anomaly record contract without importing detection rules."""
    if episode_id_at is None:
        episode_id_at = EpisodeIndex(root).episode_id_at
    records = []
    with path.open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError('Expected an anomaly object')
                for field in ('episode_index', 'start_frame', 'end_frame'):
                    if type(record.get(field)) is not int or record[field] < 0:
                        raise ValueError(f'{field} must be a nonnegative integer')
                episode_id = episode_id_at(record['episode_index'])
                if episode_id is None:
                    raise ValueError('episode_index does not address an episode of the dataset')
                if 'stream' not in record or record['stream'] not in (None, *STATE_NAMES):
                    raise ValueError('Invalid stream')
                if record['end_frame'] <= record['start_frame']:
                    raise ValueError('end_frame must be > start_frame')
                if not isinstance(record.get('reason'), str) or not record['reason'].strip():
                    raise ValueError('reason must be a nonempty string')
                records.append({key: record[key] for key in
                                ('episode_index', 'reason', 'stream', 'start_frame', 'end_frame')})
                records[-1]['episode_id'] = episode_id
            except ValueError as exc:
                raise ValueError(f'{path}:{line_number}: {exc}') from exc
    return records


def read_episode(dataset, episode):
    """One episode as the page consumes it: every stream on the shared 30 fps frame clock."""
    state = dataset.frames(episode)
    times = frame_times(len(state)).tolist()
    streams = {}
    for name in STATE_NAMES:
        values = state[:, STATE_SLICES[name]]
        streams[name] = {'times': times, 'values': (values if is_pose(name) else values[:, 0]).tolist()}
    cameras = {}
    for camera in dataset.cameras:
        path, first = dataset.video(episode, camera)
        if not path.is_file():
            raise ValueError(f'Missing camera video: {camera}')
        cameras[camera] = {'times': times, 'frames': len(times)}
        if first:
            cameras[camera]['first_frame'] = first
    eid = episode['episode_id']
    return {'episode_id': eid, 'streams': streams, 'cameras': cameras, 'end_ns': times[-1],
            'annotations': dataset.annotations.get(eid)}


class FrameReader:
    """Decode by display-order frame index; exported videos hold one frame per 1/30 s."""

    def __init__(self):
        self.lock = Lock()
        self.path = None
        self.container = None
        self.iterator = None
        self.index = -1
        self.last_frame = None
        self.last_images = {}
        self.seeked = False

    def close(self):
        if self.container is not None:
            self.container.close()
        self.path = self.container = self.iterator = self.last_frame = None
        self.last_images = {}
        self.index = -1
        self.seeked = False

    def _open(self, path):
        self.close()
        import av
        self.container = av.open(str(path))
        stream = self.container.streams.video[0]
        stream.thread_type = 'AUTO'
        # Avoid one decoder spawning a thread for every host CPU. Multi-camera episodes
        # otherwise create hundreds of FFmpeg threads and can exceed small container limits.
        stream.thread_count = min(4, os.cpu_count() or 1)
        self.iterator = self.container.decode(video=0)
        self.path = path

    def _seek(self, index):
        stream = self.container.streams.video[0]
        # Exported MP4s have one display frame per tick of their 30 Hz clock.
        # Other videos retain the sequential, display-order fallback.
        if (getattr(stream, 'average_rate', None) != 30
                or not getattr(stream, 'time_base', None)
                or not hasattr(self.container, 'seek')):
            return False
        origin = stream.start_time or 0
        target = origin + int(Fraction(index, 30) / stream.time_base)
        self.container.seek(target, stream=stream, backward=True)
        self.iterator = self.container.decode(video=0)
        self.index = -1
        self.seeked = True
        return True

    def get(self, path, index, width):
        with self.lock:
            return self._get(path, index, width)

    def _get(self, path, index, width):
        if self.path != path:
            self._open(path)
        restarted = self.index >= 0 and (index < self.index or index - self.index > 120)
        if restarted:
            # Repeated seeks on one FFmpeg decoder retain substantial native buffers.
            # Reopen before discontinuities so scrub traffic cannot grow without bound.
            self._open(path)
        if restarted or index - self.index > 120:
            self._seek(index)
        while self.index < index:
            frame = next(self.iterator)
            if self.seeked:
                stream = self.container.streams.video[0]
                if frame.pts is None or frame.time_base is None:
                    self._open(path)
                    continue
                ordinal = round((frame.pts - (stream.start_time or 0)) * frame.time_base * 30)
                if ordinal < 0 or (self.index >= 0 and ordinal != self.index + 1) or ordinal > index:
                    self._open(path)
                    continue
                self.index = ordinal
            else:
                self.index += 1
            if self.index == index:
                self.last_frame = frame
                self.last_images = {}
                self.seeked = False
        if width not in self.last_images:
            frame = self.last_frame
            if frame.width > width:
                height = max(1, round(frame.height * width / frame.width))
                frame = frame.reformat(width=width, height=height, format='rgb24')
            image = frame.to_image()
            output = BytesIO()
            image.save(output, format='JPEG', quality=80)
            self.last_images[width] = output.getvalue()
        return self.last_images[width]


def serve(root, host, port, anomalies_path=None, pairs_path=None):
    pairs = None
    if root.is_file():
        if anomalies_path:
            raise ValueError('Anomaly overrides require one layout')
        episode_index = LayoutBrowser(root)
        if pairs_path is not None:
            pairs = PairBrowser(episode_index, pairs_path)
        anomalies = None
    else:
        if pairs_path is not None:
            raise ValueError('--pairs requires a catalog.parquet')
        episode_index = EpisodeIndex(root)
        if anomalies_path is None and (root / 'anomalies.jsonl').is_file():
            anomalies_path = root / 'anomalies.jsonl'
        anomalies = read_anomalies(root, anomalies_path, episode_index.episode_id_at) \
            if anomalies_path is not None else None
    readers = {}
    readers_lock = Lock()
    static_files = {
        '/': ((HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8'),
        **{'/' + name: ((HERE / name).read_bytes(), 'text/javascript; charset=utf-8')
           for name in ('pose3d.js', 'state_curves.js', 'navigation.js', 'anomalies.js', 'episodes.js', 'instructions.js',
                        'player.js', 'pairs.js', 'vendor/three.module.min.js', 'vendor/three.core.min.js')},
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        # Send frame bodies immediately after the headers on persistent connections.
        disable_nagle_algorithm = True

        def reply(self, status, body, content_type):
            try:
                self.send_response(status)
                if (len(body) > 4096 and content_type.startswith(('application/json', 'text/'))
                        and 'gzip' in getattr(self, 'headers', {}).get('Accept-Encoding', '')):
                    body = gzip.compress(body, compresslevel=1)
                    self.send_header('Content-Encoding', 'gzip')
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # The browser may cancel an image request while scrubbing.
                pass

        def send_video(self, path):
            with path.open('rb') as source:
                stat = os.fstat(source.fileno())
                size = stat.st_size
                start, end = 0, size - 1
                requested = self.headers.get('Range')
                if requested is not None:
                    match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested.strip())
                    if match and any(match.groups()):
                        left, right = match.groups()
                        if left:
                            start = int(left)
                            if right:
                                end = min(int(right), end)
                        else:
                            start = max(0, size - int(right))
                    else:
                        start = size
                    if start > end:
                        self.send_response(416)
                        self.send_header('Content-Range', f'bytes */{size}')
                        self.send_header('Content-Length', '0')
                        self.end_headers()
                        return
                self.send_response(206 if requested else 200)
                self.send_header('Content-Type', 'video/mp4')
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Cache-Control', 'private, no-cache')
                self.send_header('ETag', f'"{stat.st_mtime_ns:x}-{size:x}"')
                if requested:
                    self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                remaining = end - start + 1
                self.send_header('Content-Length', str(remaining))
                try:
                    self.end_headers()
                    source.seek(start)
                    while remaining:
                        block = source.read(min(256 * 1024, remaining))
                        if not block:
                            self.close_connection = True
                            break
                        self.wfile.write(block)
                        remaining -= len(block)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # Browsers cancel ranges when switching episodes or seeking.

        def do_GET(self):
            parsed = urlsplit(self.path)
            query = parse_qs(parsed.query)
            try:
                if parsed.path in static_files:
                    body, content_type = static_files[parsed.path]
                    self.reply(200, body, content_type)
                    return
                if parsed.path == '/api/pairs' and pairs is not None:
                    payload = pairs.page(query)
                elif parsed.path in ('/api/dataset', '/api/episodes'):
                    payload = episode_index.page(query)
                    if parsed.path == '/api/dataset':
                        payload['anomalies'] = anomalies
                        if pairs is not None:
                            payload['pairs'] = True
                elif parsed.path == '/api/episode':
                    episode_id = query['id'][0]
                    layout, episode = episode_index.resolve(episode_id)
                    payload = read_episode(layout.dataset, episode)
                    frames = len(payload['streams'][STATE_NAMES[0]]['times'])
                    if any(record['end_frame'] > frames for record in (anomalies or [])
                           if record['episode_id'] == episode_id):
                        raise ValueError(f'Anomaly interval exceeds episode length: {episode_id}')
                elif parsed.path in ('/api/frame', '/api/video'):
                    episode_id = query['id'][0]
                    camera = query['camera'][0]
                    layout, episode = episode_index.resolve(episode_id)
                    dataset = layout.dataset
                    if camera not in dataset.cameras:
                        raise KeyError(camera)
                    path, first = dataset.video(episode, camera)
                    if parsed.path == '/api/video':
                        self.send_video(path)
                        return
                    index = int(query['index'][0])
                    if not 0 <= index < episode['length']:
                        raise ValueError('Frame index outside the episode')
                    width = int(query.get('width', ['1280'])[0])
                    if not 64 <= width <= 2048:
                        raise ValueError('Invalid frame width')
                    index += first
                    with readers_lock:
                        reader = readers.get(camera)
                        if reader is None:
                            reader = readers[camera] = FrameReader()
                    self.reply(200, reader.get(path, index, width), 'image/jpeg')
                    return
                else:
                    self.reply(404, b'Not found', 'text/plain; charset=utf-8')
                    return
                self.reply(200, json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                           'application/json; charset=utf-8')
            except (KeyError, IndexError, ValueError, FileNotFoundError,
                    StopIteration, ImportError) as exc:
                self.reply(400, str(exc).encode('utf-8'), 'text/plain; charset=utf-8')

    try:
        with ThreadingHTTPServer((host, port), Handler) as server:
            print(f'Export viewer: http://{host}:{server.server_port}/')
            server.serve_forever()
    finally:
        for reader in readers.values():
            reader.close()
        episode_index.close()


def main(argv=None):
    parser = argparse.ArgumentParser(prog='loom-data view', description=__doc__.split('\n\n')[0])
    parser.add_argument('dataset', type=Path, help='Exported layout or catalog.parquet')
    parser.add_argument('--pairs', type=Path, help='Compare trajectories from a pairing Parquet file')
    parser.add_argument('--anomalies', type=Path,
                        help='Anomaly JSONL report (default: <dataset>/anomalies.jsonl if present)')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        serve(args.dataset.resolve(), args.host, args.port, args.anomalies, args.pairs)
    except KeyboardInterrupt:
        parser.exit(130, 'Viewer stopped.\n')
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Error: {exc}\n')
