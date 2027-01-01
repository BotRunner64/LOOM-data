import {createPlayer, frameUrl, orderedCameras} from './player.js';

const $ = id => document.getElementById(id);

// Reference previews need only the exported frame clock and per-camera file offsets.
function videoEpisode(item) {
  const times = Array.from({length: item.frames}, (_, i) => Math.round(i * 1e9 / 30));
  const cameras = Object.fromEntries(Object.entries(item.first_frames).map(([name, first_frame]) =>
    [name, {frames: item.frames, first_frame, times}]));
  return {key: item.id, end_ns: times.at(-1), cameras};
}

export class PairPanel {
  constructor(target) {
    this.target = target;
    this.reference = createPlayer(document.querySelector('.pair-panel'), {
      play: $('ref-play'), timeline: $('ref-timeline'), time: $('ref-time'), label: 'reference',
      error: $('ref-status'), onPlay: () => this.updatePlayback(),
    });
    const params = new URLSearchParams(location.search);
    this.kind = params.get('type');
    this.initialRef = params.get('ref');
    $('relation').onchange = () => this.request($('relation').value);
    $('ref-prev').onclick = () => this.move(-1);
    $('ref-next').onclick = () => this.move(1);
    $('ref-count').onclick = () => this.toggleCandidates($('candidates').hidden);
    document.addEventListener('click', event => {
      if (!$('ref-controls').contains(event.target)) this.toggleCandidates(false);
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !$('candidates').hidden) {
        this.toggleCandidates(false);
        $('ref-count').focus();
      }
    });
    $('both').onclick = () => {
      const play = !this.target.playing || !this.reference.playing;
      if (play !== this.target.playing) this.target.setPlaying(play);
      if (play !== this.reference.playing) this.reference.setPlaying(play);
    };
  }

  updatePlayback() {
    $('both').textContent = this.target.playing && this.reference.playing ? 'Pause both' : 'Play both';
  }

  clear() {
    this.id = null;
    $('target-id').textContent = $('target-task').textContent = '';
    this.clearReference();
  }

  clearReference() {
    this.controller?.abort();
    this.page = null;
    this.reference.clear();
    this.toggleCandidates(false);
    $('ref-video').hidden = $('ref-controls').hidden = $('both').hidden = true;
    $('ref-id').textContent = $('ref-task').textContent = $('ref-status').textContent = '';
  }

  setVisible(visible) {
    this.visible = visible;
    $('both').hidden = !visible || !this.page?.references.length;
    if (!visible) {
      this.reference.setPlaying(false);
      this.toggleCandidates(false);
    } else if (this.id && !this.page) {
      this.request(this.kind);
    } else {
      this.follow(this.target.camera);
    }
  }

  setTarget(id, task) {
    this.id = id;
    $('target-id').textContent = '#' + id;
    $('target-task').textContent = task;
    this.updateUrl();
    if (this.visible) this.request(this.kind, 0, this.initialRef);
    this.initialRef = null;
  }

  follow(camera) {
    if (this.visible) this.reference.selectCamera(camera);
    if (this.id) this.updateUrl();
  }

  updateUrl() {
    const url = new URL(location.href);
    const ref = this.page?.references[this.index];
    for (const [key, value] of Object.entries({id: this.id, type: this.kind, ref: ref?.id, camera: this.target.camera})) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    history.replaceState(null, '', url);
  }

  async request(kind, offset = 0, ref = null, position = 0) {
    this.clearReference();
    const controller = this.controller = new AbortController();
    const query = new URLSearchParams({id: this.id, offset});
    if (kind) query.set('type', kind);
    if (ref) query.set('ref', ref);
    $('ref-status').textContent = 'Loading references…';
    try {
      const response = await fetch('./api/pairs?' + query, {signal: controller.signal});
      if (!response.ok) throw new Error(await response.text());
      const page = await response.json();
      if (controller.signal.aborted) return;
      this.page = page;
      if (!page.references.length) {
        $('ref-status').textContent = 'No trajectory pairs for this episode.';
        return;
      }
      $('ref-status').textContent = '';
      $('ref-controls').hidden = false;
      $('relation').replaceChildren(...Object.keys(page.counts).map(key => {
        const label = key.replaceAll('_', ' ');
        return new Option(label[0].toUpperCase() + label.slice(1), key);
      }));
      this.kind = page.type;
      $('relation').value = page.type;
      this.select(ref ? page.references.findIndex(item => item.id === ref) : position);
    } catch (error) {
      if (controller.signal.aborted) return;
      $('ref-status').textContent = error.message;
    }
  }

  move(delta) {
    const {offset, counts, references} = this.page;
    const total = counts[this.kind];
    const next = (offset + this.index + delta + total) % total;
    if (next >= offset && next < offset + references.length) this.select(next - offset);
    else {
      const start = next - next % this.page.limit;
      this.request(this.kind, start, null, next - start);
    }
  }

  select(index) {
    this.toggleCandidates(false);
    this.index = index;
    const {offset, references, counts} = this.page;
    const item = references[index];
    $('ref-video').hidden = false;
    $('both').hidden = !this.visible;
    $('ref-id').textContent = '#' + item.id;
    $('ref-task').textContent = item.task ?? 'Not annotated';
    $('ref-status').textContent = '';
    $('ref-count').textContent = (offset + index + 1) + ' / ' + counts[this.kind];
    $('ref-prev').disabled = $('ref-next').disabled = counts[this.kind] === 1;
    this.reference.load(videoEpisode(item), {camera: this.target.camera, thumbnails: true});
    this.updateUrl();
  }

  toggleCandidates(open) {
    const list = $('candidates');
    if (list.hidden === !open) return;
    list.hidden = !open;
    $('ref-count').setAttribute('aria-expanded', String(open));
    list.replaceChildren();
    if (!open) return;
    this.page.references.forEach((item, index) => {
      const cameras = Object.keys(item.first_frames);
      const camera = cameras.includes(this.target.camera) ? this.target.camera : orderedCameras(cameras)[0];
      const image = document.createElement('img');
      image.alt = '';
      image.src = frameUrl(item.id, camera, 0, 240);
      const button = document.createElement('button');
      button.setAttribute('aria-current', String(index === this.index));
      button.title = item.task ?? '';
      button.append(image, '#' + item.id);
      button.onclick = () => {
        if (index !== this.index) this.select(index);
        else this.toggleCandidates(false);
        $('ref-count').focus();
      };
      list.append(button);
    });
  }
}
