// Keep gaps visible and seekable without creating synthetic labels.
export function intervals(steps, length) {
  const rows = [];
  let cursor = 0;
  for (const step of steps) {
    if (cursor < step.start) rows.push({start: cursor, end: step.start});
    rows.push(step);
    cursor = step.end;
  }
  if (cursor < length) rows.push({start: cursor, end: length});
  return rows;
}

export class Instructions {
  constructor(panel, seek) {
    this.panel = panel;
    this.seek = seek;
    this.list = panel.querySelector('.steps');
  }

  load(episode) {
    const times = Object.values(episode.cameras)[0].times;
    const labels = episode.annotations;
    const steps = labels ? labels.filter(row => row.type === 'subtask') :
      episode.instructions.map((row, i, all) => ({
        start: Math.round(row.start_ns * 30 / 1e9),
        end: i === all.length - 1 ? times.length : Math.round(row.end_ns * 30 / 1e9),
        text: row.text,
      }));
    this.panel.querySelector('h2').textContent = labels ? 'Episode instruction' : 'Frame instructions';
    const goal = this.panel.querySelector('.goal');
    goal.hidden = !labels;
    goal.textContent = labels?.find(row => row.type === 'task')?.text ?? 'Not annotated';
    this.panel.querySelector('h3').textContent = labels ? `Subtasks (${steps.length})` : 'Original timeline';
    this.active = null;
    this.rows = intervals(steps, times.length);
    this.list.replaceChildren(...this.rows.map(row => {
      const button = document.createElement('button');
      const time = document.createElement('span');
      time.textContent = `${(row.start / 30).toFixed(2)}–${(row.end / 30).toFixed(2)} s`;
      button.title = `Frames ${row.start}–${row.end - 1}`;
      button.append(time, document.createTextNode(row.text ?? 'Not annotated'));
      button.classList.toggle('missing', !row.text);
      button.onclick = () => this.seek(times[row.start]);
      return button;
    }));
    this.list.scrollTop = 0;
  }

  show(frame) {
    const i = this.rows.findIndex(row => row.start <= frame && frame < row.end);
    const active = this.list.children[i];
    if (active !== this.active) {
      this.active?.removeAttribute('aria-current');
      this.active = active;
      active?.setAttribute('aria-current', 'true');
      if (active && this.list.clientHeight) {
        const y = active.offsetTop - this.list.scrollTop;
        if (y < 0 || y + active.offsetHeight > this.list.clientHeight) this.list.scrollTop = active.offsetTop;
      }
    }
    return this.rows[i]?.text;
  }
}
