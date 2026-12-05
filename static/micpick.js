// Which microphone the app records from. Pure functions (also run by the Node tests), no DOM access.
// Rule: the app NEVER records from a virtual cable (CABLE Output, BlackHole, Voicemeeter, ...). While Live runs the
// cable is the Windows default microphone, so "the default" can no longer be trusted: pick a real device by id.
(function (root) {
  const VIRT = /cable|vb-audio|blackhole|voicemeeter|virtual|loopback|voice_clone|soundflower|\bnull\b/i;
  const isVirtualLabel = (l) => VIRT.test(l || "");
  const stripDefault = (l) => (l || "").replace(/^(Default|Communications) - /, "");

  // devices: MediaDeviceInfo-like [{kind, deviceId, label}], opts: {savedId, savedLabel, hintLabel}
  function realInputs(devices) {
    return (devices || []).filter(d => d.kind === "audioinput" && d.deviceId !== "default" && d.deviceId !== "communications"
      && d.label && !isVirtualLabel(d.label));
  }
  // saved choice (id, then label) -> the real mic Windows remembered before the switch -> the current default if it is
  // real -> the first real input. Returns null when there is no real microphone at all.
  function chooseMic(devices, opts) {
    opts = opts || {};
    const all = (devices || []).filter(d => d.kind === "audioinput");
    const real = realInputs(devices);
    if (!real.length) return null;
    const byLabel = (lab) => (lab && !isVirtualLabel(lab))
      ? real.find(d => d.label === lab || d.label.includes(lab) || lab.includes(d.label)) : null;
    let m = null;
    if (opts.savedId) m = real.find(d => d.deviceId === opts.savedId) || null;
    if (!m && opts.savedLabel) m = byLabel(opts.savedLabel);
    if (!m && opts.hintLabel) m = byLabel(opts.hintLabel);
    if (!m) { const def = all.find(d => d.deviceId === "default"); if (def) m = byLabel(stripDefault(def.label)); }
    return m || real[0];
  }
  const api = { isVirtualLabel, realInputs, chooseMic, stripDefault };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PVMic = api;
})(typeof window !== "undefined" ? window : globalThis);
