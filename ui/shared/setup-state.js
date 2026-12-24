/* Shared per-device / per-processing-unit calibration state helper.
   Ensures one-time setup runs once per hardware environment, and recurring
   launches go straight to Live mode unless recalibration is requested.
*/
(function (root) {
  const STORAGE_KEY = 'bp.deviceCalibration.v1';

  function computeEnvSignature(hw) {
    if (!hw || typeof hw !== 'object') return 'unknown-env';
    const gpu = hw.gpu || {};
    return [
      hw.os || 'os',
      hw.arch || 'arch',
      hw.cpu_cores || 0,
      Math.round(hw.ram_gb || 0),
      gpu.backend || 'cpu',
      gpu.name || 'none',
      window.location.host || 'local',
    ].join('|');
  }

  function readCalibration() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === 'object' ? parsed : null;
    } catch {
      return null;
    }
  }

  function writeCalibration(payload) {
    const next = {
      calibrated: true,
      updatedAt: new Date().toISOString(),
      ...payload,
    };
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore storage quota errors
    }
    return next;
  }

  function clearCalibration() {
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
  }

  function isCalibratedFor(hw) {
    const saved = readCalibration();
    if (!saved || !saved.calibrated) return false;
    if (!hw) return true;
    const sig = computeEnvSignature(hw);
    return !saved.envSignature || saved.envSignature === sig;
  }

  async function fetchHardwareSafe() {
    try {
      let token = localStorage.getItem('userToken');
      const get = () => fetch('/api/hardware', { cache: 'no-store', headers: token ? { Authorization: `Bearer ${token}` } : {} });
      let r = await get();
      if (r.status === 401) {  // no token yet, or one signed by an earlier server
        token = (await (await fetch('/api/guest', { method: 'POST' })).json()).token;
        localStorage.setItem('userToken', token);
        r = await get();
      }
      if (!r.ok) return null;
      return await r.json();
    } catch {
      return null;
    }
  }

  root.BPSetupState = {
    STORAGE_KEY,
    computeEnvSignature,
    readCalibration,
    writeCalibration,
    clearCalibration,
    isCalibratedFor,
    fetchHardwareSafe,
  };
})(typeof window === 'undefined' ? globalThis : window);
