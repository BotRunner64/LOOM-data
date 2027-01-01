import {adjacentSampleTime, sampleIndex} from './navigation.js';

const seconds = ns => (ns / 1e9).toFixed(2) + ' s';

export function frameUrl(id, camera, index, width) {
  return `./api/frame?id=${encodeURIComponent(id)}&camera=${encodeURIComponent(camera)}&index=${index}&width=${width}`;
}
// Generic camera ordering: prefer overhead/global views, push wrist/fisheye back.
// Root-word regexes avoid depending on any dataset's specific naming, so the
// cameras that look most global are treated as the best primary view.
const CAMERA_HINTS = [
  [/top|overhead|bird|global|high/, 100],
  [/head/, 50], [/front/, 20],
  [/wrist|hand|gripper/, -100], [/fisheye/, -20],
];
export function orderedCameras(ids) {
  const score = id => CAMERA_HINTS.reduce((sum, [re, weight]) => sum + (re.test(id) ? weight : 0), 0);
  return [...ids].sort((a, b) => score(b) - score(a) || a.localeCompare(b));
}

// Each side has its own clock, camera elements and decoder lifecycle.
export function createPlayer(root, {play, timeline, time, label, error, onTime, onCamera, onPlay}) {
  const primary = root.querySelector('.primary-camera');
  const strip = root.querySelector('.filmstrip');
  const name = root.querySelector('.camera-name');
  let data = null, currentNs = 0, playing = false, playbackOriginMs = 0;
  let primaryCameraId = null, secondaryTimer = null, lastSecondaryNs = null;
  let cameraCards = {}, videos = {}, nativePlayback = false, filmstripPreviews = false;

  function setPlaying(value) {
    if (value && !data) return;
    if (value && currentNs >= data.end_ns) currentNs = 0;
    playing = value;
    if (playing && nativePlayback) {
      for (const [camera, video] of Object.entries(videos)) {
        if (filmstripPreviews && camera !== primaryCameraId) continue;
        if (!video.hasAttribute('src')) video.src = videoUrl(data, camera);
      }
      seekVideos();
      startVideo(primaryCameraId);
    } else if (playing) {
      playbackOriginMs = performance.now() - currentNs / 1e6;
    } else {
      for (const video of Object.values(videos)) video.pause();
      if (data && filmstripPreviews) scheduleSecondaryCameras();
    }
    play.textContent = playing ? '❚❚ Pause' : '▶ Play';
    play.setAttribute('aria-label', (playing ? 'Pause' : 'Play') + ' ' + label);
    onPlay?.(playing);
  }
  function mediaTime(camera) {
    const stream = data.cameras[camera];
    // Seek inside the frame interval, including when a rounded timestamp falls just below its boundary.
    return ((stream.first_frame || 0) + sampleIndex(stream.times, currentNs) + 0.25) / 30;
  }
  function seekVideos() {
    for (const [camera, video] of Object.entries(videos)) {
      if (!video.hasAttribute('src')) continue;
      const target = mediaTime(camera);
      if (Math.abs(video.currentTime - target) > 0.002) video.currentTime = target;
    }
  }
  function startVideo(camera) {
    const video = videos[camera];
    video.play().catch(error => {
      if (error.name !== 'AbortError' && playing && videos[camera] === video) useFramePlayback();
    });
  }
  function useFramePlayback() {
    if (!nativePlayback) return;
    nativePlayback = false;
    for (const [camera, video] of Object.entries(videos)) {
      video.pause();
      cameraCards[camera].classList.remove('show-video');
    }
    playbackOriginMs = performance.now() - currentNs / 1e6;
    render();
  }
  function showVideoFrame(camera, time) {
    if (!playing || !nativePlayback || camera !== primaryCameraId || videos[camera].seeking) return;
    const stream = data.cameras[camera];
    const index = Math.max(0, Math.round(time * 30) - (stream.first_frame || 0));
    currentNs = stream.times[Math.min(index, stream.frames - 1)];
    if (index >= stream.frames - 1) setPlaying(false);
    render();
  }
  function videoUrl(episode, camera) {
    return './api/video?' + new URLSearchParams({id: episode.key, camera});
  }
  function setupVideo(camera, episode, primary, preview) {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = primary ? 'auto' : 'metadata';
    video.setAttribute('aria-label', camera + ' video');
    video.onloadeddata = () => {
      if (!nativePlayback || data !== episode || !video.hasAttribute('src')) return;
      cameraCards[camera].classList.add('show-video');
      if (!filmstripPreviews && camera === primaryCameraId)
        for (const follower of Object.values(videos)) follower.preload = 'auto';
    };
    video.onplaying = () => {
      if (!playing || !nativePlayback || data !== episode || filmstripPreviews) return;
      cameraCards[camera].classList.add('show-video');
      if (camera === primaryCameraId) {
        for (const other of Object.keys(videos)) {
          if (other === camera) continue;
          videos[other].currentTime = mediaTime(other);
          startVideo(other);
        }
      }
    };
    video.onwaiting = () => {
      if (playing && nativePlayback && camera === primaryCameraId && data === episode)
        for (const [other, follower] of Object.entries(videos)) if (other !== camera) follower.pause();
    };
    video.onended = () => {
      if (playing && nativePlayback && camera === primaryCameraId && data === episode) {
        currentNs = data.end_ns;
        setPlaying(false);
        render();
      }
    };
    video.onerror = () => { if (data === episode) useFramePlayback(); };
    if (video.requestVideoFrameCallback) {
      const presented = (_, frame) => {
        if (data !== episode) return;
        const index = Math.round(frame.mediaTime * 30) - (episode.cameras[camera].first_frame || 0);
        if (nativePlayback && !playing && episode.cameras[camera].times[index] !== undefined)
          cameraCards[camera].querySelector('.detail').textContent = 'Sampled at ' + seconds(episode.cameras[camera].times[index]);
        showVideoFrame(camera, frame.mediaTime);
        video.requestVideoFrameCallback(presented);
      };
      video.requestVideoFrameCallback(presented);
    }
    // In the catalog, preview individual frames until playback is requested.
    if (nativePlayback && !preview) video.src = videoUrl(episode, camera);
    return video;
  }
  function setPrimaryCamera(camera) {
    if (camera === primaryCameraId) return;
    if (filmstripPreviews && videos[primaryCameraId]?.hasAttribute('src')) {
      const previous = videos[primaryCameraId];
      previous.pause();
      previous.removeAttribute('src');
      previous.load();
      cameraCards[primaryCameraId].classList.remove('show-video');
    }
    primaryCameraId = camera;
    lastSecondaryNs = null;
    if (secondaryTimer !== null) { clearTimeout(secondaryTimer); secondaryTimer = null; }
    name.textContent = camera;
    for (const [id, card] of Object.entries(cameraCards)) {
      card.classList.toggle('primary', id === camera);
      card.classList.toggle('secondary', id !== camera);
      card.setAttribute('aria-current', id === camera ? 'true' : 'false');
      (id === camera ? primary : strip).append(card);
    }
    if (nativePlayback && playing) {
      if (filmstripPreviews) videos[camera].src = videoUrl(data, camera);
      seekVideos();
      startVideo(camera);
    }
  }
  function requestCameraFrame(camera, index) {
    const img = cameraCards[camera].querySelector('img');
    if (!img || !cameraCards[camera].clientWidth) return;
    const width = Math.max(160, Math.min(1600, Math.ceil(cameraCards[camera].clientWidth * (window.devicePixelRatio || 1))));
    const request = `${index}:${width}`;
    if (index < 0) {
      if (img.dataset.request) img.removeAttribute('src');
      img.dataset.request = ''; img.dataset.loading = ''; delete img.dataset.sampleNs;
      cameraCards[camera].querySelector('.detail').textContent = 'Waiting for first frame';
    } else if (img.dataset.request !== request && img.dataset.loading !== '1') {
      // Coalesce scrubs: finish the in-flight decode, then request the newest sample.
      img.dataset.loading = '1'; img.dataset.request = request;
      img.dataset.requestNs = data.cameras[camera].times[index];
      img.src = frameUrl(data.key, camera, index, width);
    }
  }
  function renderSecondaryCameras() {
    if (!data) return;
    for (const [camera, stream] of Object.entries(data.cameras)) {
      if (camera === primaryCameraId) continue;
      requestCameraFrame(camera, sampleIndex(stream.times, currentNs));
    }
  }
  function scheduleSecondaryCameras() {
    if (!data) return;
    if (playing) {
      if (lastSecondaryNs !== null && Math.abs(currentNs - lastSecondaryNs) < 1e9 / (filmstripPreviews ? 2 : 12)) return;
      lastSecondaryNs = currentNs;
      renderSecondaryCameras();
      return;
    }
    if (secondaryTimer !== null) clearTimeout(secondaryTimer);
    const episode = data;
    secondaryTimer = setTimeout(() => {
      secondaryTimer = null;
      if (data !== episode || playing) return;
      lastSecondaryNs = currentNs;
      renderSecondaryCameras();
    }, 150);
  }
  function render() {
    if (!data) return;
    // While playing, compare the states with the frame that has actually loaded.
    const primaryImage = cameraCards[primaryCameraId]?.querySelector('img');
    const shownNs = playing && !nativePlayback && primaryImage?.dataset.sampleNs ? Number(primaryImage.dataset.sampleNs) : currentNs;
    const end = Math.max(data.end_ns, 1);
    timeline.value = Math.round(shownNs / end * 1000);
    time.textContent = seconds(shownNs) + ' / ' + seconds(data.cameras[primaryCameraId].frames * 1e9 / 30);
    onTime?.(shownNs, sampleIndex(data.cameras[primaryCameraId].times, shownNs));
    // Keep connections available for navigation while comparing two multi-camera episodes.
    if (nativePlayback && filmstripPreviews && videos[primaryCameraId].hasAttribute('src'))
      scheduleSecondaryCameras();
    if (playing && nativePlayback) {
      cameraCards[primaryCameraId].querySelector('.detail').textContent = 'Sampled at ' + seconds(shownNs);
      for (const [camera, video] of Object.entries(videos)) {
        if (camera !== primaryCameraId && !video.paused && !video.seeking &&
            Math.abs(video.currentTime - mediaTime(camera)) > 0.15) video.currentTime = mediaTime(camera);
      }
    } else if (nativePlayback && videos[primaryCameraId].hasAttribute('src')) {
      seekVideos();
    } else {
      if (primaryImage) requestCameraFrame(primaryCameraId, sampleIndex(data.cameras[primaryCameraId].times, currentNs));
      scheduleSecondaryCameras();
    }
  }
  function clear() {
    data = null;
    setPlaying(false);
    clearTimeout(secondaryTimer);
    for (const video of Object.values(videos)) {
      video.removeAttribute('src');
      video.load();
    }
    primary.replaceChildren();
    strip.replaceChildren();
    name.textContent = '';
    cameraCards = {};
    videos = {};
    primaryCameraId = null;
    timeline.disabled = play.disabled = true;
    timeline.value = 0;
    time.textContent = '';
  }
  function load(episode, {startNs = 0, camera: preferred, preview = true, thumbnails = false} = {}) {
    clear();
    data = episode;
    filmstripPreviews = thumbnails;
    currentNs = startNs;
    timeline.disabled = play.disabled = false;
    nativePlayback = Boolean(document.createElement('video').canPlayType('video/mp4; codecs="avc1.42E01E"'));
    const cameras = orderedCameras(Object.keys(data.cameras));
    for (const camera of cameras) {
      const card = document.createElement('button'); card.type = 'button'; card.className = 'camera';
      card.dataset.camera = camera;
      card.title = 'Focus here and use Left/Right arrows to step this camera stream';
      card.setAttribute('aria-label', `Switch to ${camera} camera`);
      const img = document.createElement('img'); img.alt = camera + ' current frame';
      img.onload = () => {
        if (!data || !img.isConnected || !img.dataset.request) return;
        img.dataset.loading = '';
        img.dataset.sampleNs = img.dataset.requestNs;
        detail.textContent = 'Sampled at ' + seconds(Number(img.dataset.sampleNs));
        if (!playing) requestCameraFrame(camera, sampleIndex(data.cameras[camera].times, currentNs));
      };
      img.onerror = () => {
        if (!img.isConnected || !img.dataset.request) return;
        img.dataset.loading = '';
        if (camera === primaryCameraId && !(nativePlayback && playing)) {
          setPlaying(false);
          error.textContent = `Could not decode ${label} camera ${camera}. Check PyAV and Pillow.`;
        }
      };
      const title = document.createElement('span'); title.className = 'camera-title'; title.textContent = camera;
      const detail = document.createElement('span'); detail.className = 'detail';
      videos[camera] = setupVideo(camera, episode, camera === cameras[0], preview);
      card.append(img, videos[camera], title, detail);
      card.addEventListener('click', () => { setPrimaryCamera(camera); render(); onCamera?.(camera); });
      cameraCards[camera] = card;
    }
    setPrimaryCamera(cameras.includes(preferred) ? preferred : cameras[0]);
    render();
  }
  function seek(ns) {
    if (!data) return;
    setPlaying(false);
    currentNs = ns;
    render();
  }
  function tick(now) {
    if (playing && nativePlayback) {
      const video = videos[primaryCameraId];
      if (!video.requestVideoFrameCallback && !video.paused)
        showVideoFrame(primaryCameraId, Math.floor(video.currentTime * 30) / 30);
    } else if (playing && data) {
      currentNs = Math.min(data.end_ns, Math.max(0, (now - playbackOriginMs) * 1e6));
      if (currentNs >= data.end_ns) setPlaying(false);
      render();
    }
    requestAnimationFrame(tick);
  }
  timeline.addEventListener('input', () => {
    if (!data) return;
    currentNs = Number(timeline.value) / 1000 * data.end_ns;
    if (playing && nativePlayback) seekVideos();
    else if (playing) playbackOriginMs = performance.now() - currentNs / 1e6;
    render();
  });
  play.addEventListener('click', () => {
    if (!data) return;
    setPlaying(!playing);
    render();
  });
  root.addEventListener('keydown', event => {
    const card = event.target.closest('.camera');
    if (!card || !data || !['ArrowLeft', 'ArrowRight'].includes(event.key) ||
        event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const times = data.cameras[card.dataset.camera].times;
    seek(adjacentSampleTime(times, currentNs, event.key === 'ArrowLeft' ? -1 : 1));
  });
  requestAnimationFrame(tick);
  return {
    load, clear, seek, setPlaying,
    get camera() { return primaryCameraId; },
    get playing() { return playing; },
    get position() { return currentNs; },
    selectCamera(camera) {
      if (cameraCards[camera]) setPrimaryCamera(camera);
      render();
    },
  };
}
