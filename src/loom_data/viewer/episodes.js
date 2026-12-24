// Keep the episode selector bounded even for manifests with hundreds of thousands of records.
export class EpisodeBrowser {
  constructor({select, previous, next, status, source, random}, onSelect) {
    Object.assign(this, {select, previous, next, status, source, random, onSelect});
    this.page = {episodes: [], offset: 0, limit: 100, total: 0};
    this.selectedId = null;
    this.generation = 0;
    this.setBusy(true);
    select.addEventListener('change', () => {
      const id = select.value;
      this.setSelected(id);
      onSelect(id);
    });
    source?.addEventListener('change', () => this.loadPage(0));
    random?.addEventListener('click', () => {
      const n = Math.floor(Math.random() * this.page.total);
      return this.loadPage(n - n % this.page.limit, n % this.page.limit);
    });
    previous.addEventListener('click', () => this.loadPage(Math.max(0, this.page.offset - this.page.limit)));
    next.addEventListener('click', () => this.loadPage(this.page.offset + this.page.limit));
  }

  setBusy(busy) {
    if (this.source) this.source.disabled = busy;
    if (this.random) this.random.disabled = busy || !this.page.total;
    this.select.disabled = busy || !this.select.options.length;
    this.previous.disabled = busy || this.page.offset === 0;
    this.next.disabled = busy || this.page.offset + this.page.limit >= this.page.total;
    if (busy) this.status.textContent = 'Loading episodes…';
  }

  setSelected(id) {
    this.selectedId = id;
    this.render();
  }

  render() {
    const options = this.page.episodes.map((id, i) => {
      const goal = this.page.goals?.[i];
      const label = this.page.source ? id.split(':')[1] : id;
      return new Option(goal ? goal + ' — ' + label : label, id);
    });
    // An anomaly can jump to an episode outside the current page.
    if (this.selectedId && !this.page.episodes.includes(this.selectedId)) {
      options.unshift(new Option('Current: ' + this.selectedId, this.selectedId));
    }
    this.select.replaceChildren(...options);
    if (this.selectedId) this.select.value = this.selectedId;
  }

  async request(offset, initial = false, source = this.source?.value) {
    this.controller?.abort();
    const controller = this.controller = new AbortController();
    const token = ++this.generation;
    this.setBusy(true);
    try {
      const query = new URLSearchParams({offset: String(offset), limit: '100'});
      if (source) query.set('source', source);
      const response = await fetch((initial ? './api/dataset?' : './api/episodes?') + query,
        {signal: controller.signal});
      if (!response.ok) throw new Error(await response.text());
      const page = await response.json();
      if (token !== this.generation) return null;
      if (initial && offset && !page.episodes.length) return this.request(0, true, source);
      this.page = page;
      if (initial && page.sources) {
        this.source.replaceChildren(...Object.entries(page.sources).map(([name, count]) =>
          new Option(name + ' · ' + count.toLocaleString(), name)));
        this.source.value = page.source;
        this.source.hidden = this.random.hidden = false;
      }
      if (initial) this.selectedId = page.episodes[0] ?? null;
      this.render();
      this.status.textContent = page.total
        ? `${page.offset + 1}–${page.offset + page.episodes.length} of ${page.total.toLocaleString()}`
        : 'No episodes';
      return page;
    } catch (error) {
      if (token !== this.generation || error.name === 'AbortError') return null;
      throw error;
    } finally {
      if (token === this.generation) this.setBusy(false);
    }
  }

  async initialize(params = new URLSearchParams()) {
    const source = params.get('source');
    const n = Number(params.get('index'));
    const index = source && Number.isSafeInteger(n) && n > 0 ? n : 0;
    const position = index % this.page.limit;
    const page = await this.request(index - position, true, source);
    if (page?.source && page.episodes[position]) this.setSelected(page.episodes[position]);
    return page;
  }

  async loadPage(offset, position = 0) {
    try {
      const page = await this.request(offset);
      if (page?.source && page.episodes.length) {
        this.setSelected(page.episodes[position]);
        this.onSelect(this.selectedId);
      }
    } catch (error) {
      if (this.source) this.source.value = this.page.source ?? '';
      this.status.textContent = 'Failed to load episodes: ' + error.message;
    }
  }
}
