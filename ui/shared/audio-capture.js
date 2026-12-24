/* Shared 16 kHz browser audio capture helper for Live, Presentation, and Room views.
   Captures at the hardware's native sample rate and downsamples cleanly to 16 kHz Float32 PCM
   using /ui/live-speech/audio-processor.js (with anti-aliased ScriptProcessor fallback).
*/
(function (root) {
  function computeRms(samples) {
    if (!samples || !samples.length) return 0;
    let sum = 0;
    for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
    return Math.sqrt(sum / samples.length);
  }

  function createLinearDownsampler(inputRate, targetRate = 16000) {
    const ratio = inputRate / targetRate;
    const needsResample = Math.abs(inputRate - targetRate) > 1;
    let phase = 0;
    let prev = 0;
    let hasPrev = false;
    let lpPrev = 0;
    const alpha = needsResample ? Math.min(1, (2 * Math.PI * 7200) / (inputRate + 2 * Math.PI * 7200)) : 1;

    return function pushBlock(block) {
      if (!needsResample) return block.slice();
      const filtered = new Float32Array(block.length);
      for (let i = 0; i < block.length; i++) {
        lpPrev = lpPrev + alpha * (block[i] - lpPrev);
        filtered[i] = lpPrev;
      }
      if (!hasPrev) {
        prev = filtered[0] || 0;
        hasPrev = true;
      }
      const out = [];
      let pos = phase;
      while (pos < filtered.length) {
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const s0 = idx === 0 ? prev : filtered[idx - 1];
        const s1 = filtered[idx];
        out.push(s0 + (s1 - s0) * frac);
        pos += ratio;
      }
      phase = pos - filtered.length;
      prev = filtered[filtered.length - 1] || 0;
      return new Float32Array(out);
    };
  }

  async function start16kCapture({ stream, onFrame, onLevel }) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const audioCtx = new AudioCtx({ latencyHint: 'interactive' });
    if (audioCtx.state === 'suspended') await audioCtx.resume();

    const source = audioCtx.createMediaStreamSource(stream);
    const silent = audioCtx.createGain();
    silent.gain.value = 0;

    let workletNode = null;
    let scriptNode = null;

    if (audioCtx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
      try {
        await audioCtx.audioWorklet.addModule('/ui/live-speech/audio-processor.js');
        workletNode = new AudioWorkletNode(audioCtx, 'audio-processor');
        workletNode.port.onmessage = (event) => {
          const frame = event.data;
          if (!frame || !frame.length) return;
          if (typeof onLevel === 'function') onLevel(computeRms(frame));
          if (typeof onFrame === 'function') onFrame(frame);
        };
        source.connect(workletNode);
        workletNode.connect(silent);
        silent.connect(audioCtx.destination);
      } catch {
        workletNode = null;
      }
    }

    if (!workletNode) {
      const downsample = createLinearDownsampler(audioCtx.sampleRate, 16000);
      scriptNode = audioCtx.createScriptProcessor(2048, 1, 1);
      scriptNode.onaudioprocess = (e) => {
        const resampled = downsample(e.inputBuffer.getChannelData(0));
        if (!resampled.length) return;
        if (typeof onLevel === 'function') onLevel(computeRms(resampled));
        if (typeof onFrame === 'function') onFrame(resampled);
      };
      source.connect(scriptNode);
      scriptNode.connect(silent);
      silent.connect(audioCtx.destination);
    }

    return {
      sampleRate: audioCtx.sampleRate,
      setDuplexGain(gain) {
        if (workletNode) workletNode.port.postMessage({ type: 'duplex_gate', gain });
      },
      clearBuffer() {
        if (workletNode) workletNode.port.postMessage('clear_buffer');
      },
      async stop() {
        if (workletNode) { workletNode.disconnect(); workletNode = null; }
        if (scriptNode) { scriptNode.disconnect(); scriptNode = null; }
        source.disconnect();
        silent.disconnect();
        await audioCtx.close().catch(() => {});
      },
    };
  }

  root.BPAudioCapture = { start16kCapture, computeRms };
})(typeof window === 'undefined' ? globalThis : window);
