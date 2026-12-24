/* Anti-aliased 16 kHz Float32 PCM capture processor for browser AudioWorklet.
   Converts any hardware AudioContext sample rate (44.1 kHz, 48 kHz, 96 kHz, or native 16 kHz)
   into exact 480-sample (30 ms) 16 kHz frames with a 4th-order Butterworth low-pass filter
   below the 8 kHz Nyquist ceiling to avoid aliasing before STT / VAD.
*/
class AudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.inputRate = typeof sampleRate === 'number' && sampleRate > 0 ? sampleRate : 16000;
    this.ratio = this.inputRate / this.targetRate;
    this.needsResample = Math.abs(this.inputRate - this.targetRate) > 1;
    this.bufferSize = 480; // 30 ms at 16 kHz
    this.audioBuffer = new Float32Array(this.bufferSize);
    this.bufferIndex = 0;

    // Continuous fractional phase & previous filtered sample across 128-frame quanta
    this.phase = 0;
    this.prevFiltered = 0;
    this.hasPrev = false;

    // Duplex echo-guard gain (1.0 normal, ~0.0-0.12 when TTS output is active on open speakers)
    this.duplexGain = 1.0;

    // Two cascaded biquad low-pass sections (4th-order Butterworth at 7200 Hz)
    this.lpSections = this.needsResample ? AudioProcessor.createLowPassCascade(this.inputRate, 7200) : [];

    this.port.onmessage = (event) => {
      const data = event.data;
      if (data === 'clear_buffer') {
        this.bufferIndex = 0;
        this.audioBuffer.fill(0);
        this.phase = 0;
        this.hasPrev = false;
        this.prevFiltered = 0;
        for (const s of this.lpSections) {
          s.x1 = s.x2 = s.y1 = s.y2 = 0;
        }
      } else if (data && typeof data === 'object' && data.type === 'duplex_gate') {
        const g = Number(data.gain);
        if (Number.isFinite(g) && g >= 0 && g <= 1) {
          this.duplexGain = g;
        }
      }
    };
  }

  static createLowPassCascade(fs, cutoffHz) {
    const fc = Math.min(cutoffHz, fs * 0.44);
    const omega = (2 * Math.PI * fc) / fs;
    const sinW = Math.sin(omega);
    const cosW = Math.cos(omega);
    // 4th-order Butterworth Q factors: 0.5411961 and 1.3065630
    return [0.5411961, 1.306563].map((q) => {
      const alpha = sinW / (2 * q);
      const a0 = 1 + alpha;
      return {
        b0: ((1 - cosW) / 2) / a0,
        b1: (1 - cosW) / a0,
        b2: ((1 - cosW) / 2) / a0,
        a1: (-2 * cosW) / a0,
        a2: (1 - alpha) / a0,
        x1: 0,
        x2: 0,
        y1: 0,
        y2: 0,
      };
    });
  }

  filterSample(x) {
    let v = x;
    for (let s = 0; s < this.lpSections.length; s++) {
      const sec = this.lpSections[s];
      const y = sec.b0 * v + sec.b1 * sec.x1 + sec.b2 * sec.x2 - sec.a1 * sec.y1 - sec.a2 * sec.y2;
      sec.x2 = sec.x1;
      sec.x1 = v;
      sec.y2 = sec.y1;
      sec.y1 = y;
      v = y;
    }
    return v;
  }

  emitSample(sample) {
    this.audioBuffer[this.bufferIndex++] = sample * this.duplexGain;
    if (this.bufferIndex === this.bufferSize) {
      this.port.postMessage(this.audioBuffer.slice());
      this.bufferIndex = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const channelData = input[0];
    const len = channelData.length;

    if (!this.needsResample) {
      for (let i = 0; i < len; i++) {
        this.emitSample(channelData[i]);
      }
      return true;
    }

    // Filter the whole render quantum in order, preserving prevFiltered for fractional boundary
    let prev = this.hasPrev ? this.prevFiltered : this.filterSample(channelData[0]);
    const filtered = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      filtered[i] = this.filterSample(channelData[i]);
    }

    let pos = this.phase;
    while (pos < len) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = idx === 0 ? prev : filtered[idx - 1];
      const s1 = filtered[idx];
      this.emitSample(s0 + (s1 - s0) * frac);
      pos += this.ratio;
    }

    this.phase = pos - len;
    this.prevFiltered = filtered[len - 1];
    this.hasPrev = true;
    return true;
  }
}

registerProcessor('audio-processor', AudioProcessor);
