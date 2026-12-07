/**
 * Streaming stop-string detector with hold-back buffer.
 * Ensures a partial stop marker (e.g. "<|im_") never leaks to the UI
 * across token boundaries, while emitting safe prefixes immediately.
 */

export class StopStringMatcher {
  private readonly stopStrings: string[];
  private readonly maxStopLen: number;
  private buffer = '';
  private stopped = false;
  private matchedStop: string | null = null;

  constructor(stopStrings?: string[]) {
    this.stopStrings = (stopStrings ?? []).filter((s) => s.length > 0);
    this.maxStopLen = this.stopStrings.reduce((m, s) => Math.max(m, s.length), 0);
  }

  public push(chunk: string): { emit: string; matched: string | null } {
    if (this.stopped) {
      return { emit: '', matched: this.matchedStop };
    }
    if (!chunk) {
      return { emit: '', matched: null };
    }

    this.buffer += chunk;

    // Check for any complete stop string at earliest index
    let earliestIdx = -1;
    let earliestStop: string | null = null;
    for (const s of this.stopStrings) {
      const idx = this.buffer.indexOf(s);
      if (idx !== -1 && (earliestIdx === -1 || idx < earliestIdx)) {
        earliestIdx = idx;
        earliestStop = s;
      }
    }

    if (earliestIdx !== -1 && earliestStop !== null) {
      const emit = this.buffer.slice(0, earliestIdx);
      this.buffer = '';
      this.stopped = true;
      this.matchedStop = earliestStop;
      return { emit, matched: earliestStop };
    }

    // Determine longest suffix of buffer that could be a prefix of any stop string
    let holdLen = 0;
    const maxCheck = Math.min(this.buffer.length, this.maxStopLen - 1);
    for (let len = maxCheck; len >= 1; len--) {
      const tail = this.buffer.slice(this.buffer.length - len);
      if (this.stopStrings.some((s) => s.startsWith(tail))) {
        holdLen = len;
        break;
      }
    }

    const safeLen = this.buffer.length - holdLen;
    if (safeLen <= 0) {
      return { emit: '', matched: null };
    }
    const emit = this.buffer.slice(0, safeLen);
    this.buffer = this.buffer.slice(safeLen);
    return { emit, matched: null };
  }

  public flush(): string {
    if (this.stopped) return '';
    const rem = this.buffer;
    this.buffer = '';
    return rem;
  }

  public isStopped(): boolean {
    return this.stopped;
  }
}
