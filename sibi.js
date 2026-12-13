// MediaPipe gives 21 normalised (x,y,z) landmarks. Match the float32
// operations in Proyek_SIBI, including the aspect ratio and wrist origin.
const Sibi = (() => {
  const { labels, trees } = globalThis.SIBI_MODEL;
  if (labels.join('') !== 'ABCDEFGHIKLMNOPQRSTUVWXY' || !trees.length) {
    throw new Error('Model alfabet tidak sesuai.');
  }

  function features(points, width, height) {
    if (points?.length !== 21 || !width || !height) return null;
    const x = new Float32Array(63);
    const f = Math.fround;
    const ratio = f(height / width);
    for (let i = 0; i < points.length; i++) {
      x[3*i] = points[i].x;
      x[3*i+1] = f(points[i].y) * ratio;
      x[3*i+2] = points[i].z;
    }
    const wrist = x.slice(0, 3);
    let maxSquared = 0;
    for (let i = 0; i < x.length; i += 3) {
      let squared = 0;
      for (let j = 0; j < 3; j++) {
        x[i+j] -= wrist[j];
        squared = f(squared + f(x[i+j] * x[i+j]));
      }
      maxSquared = Math.max(maxSquared, squared);
    }
    const scale = f(Math.sqrt(maxSquared));
    if (!Number.isFinite(scale) || scale < 1e-8) return null;
    for (let j = 0; j < x.length; j++) x[j] /= scale;
    return x;
  }

  // Same as sklearn's predict_proba: average the class distribution of
  // the reached leaf in each tree. Pure leaves store just one class index.
  function probabilities(x) {
    const totals = new Float64Array(labels.length);
    for (const tree of trees) {
      let i = 0;
      while (tree[i].length === 3) {
        const [feature, threshold, right] = tree[i];
        i = x[feature] <= threshold ? i + 1 : right;
      }
      const leaf = tree[i];
      if (typeof leaf === 'number') totals[leaf]++;
      else for (let k = 0; k < labels.length; k++) totals[k] += leaf[k];
    }
    return totals.map(value => value / trees.length);
  }

  function recognize(points, width, height) {
    const input = features(points, width, height);
    if (!input) return [];
    const scores = probabilities(input);
    return labels.map((label, i) => ({label, score: scores[i]}))
      .sort((a,b) => b.score - a.score).slice(0, 3);
  }

  // Bundle local binaries so opening index.html also works without a server.
  function bytes(base64) {
    const raw = atob(base64);
    const data = new Uint8Array(raw.length);
    for (let i = 0; i < data.length; i++) data[i] = raw.charCodeAt(i);
    return data;
  }

  async function loadDetector() {
    const {loader, wasm, task} = globalThis.SIBI_HAND;
    const url = (data, type) => URL.createObjectURL(new Blob([bytes(data)], {type}));
    const wasmLoaderPath = url(loader, 'text/javascript');
    const wasmBinaryPath = url(wasm, 'application/wasm');
    try {
      return await VisionSibi.HandLandmarker.createFromOptions(
        {wasmLoaderPath, wasmBinaryPath},
        {baseOptions: {modelAssetBuffer: bytes(task), delegate: 'CPU'},
         runningMode: 'IMAGE', numHands: 1}
      );
    } finally {
      URL.revokeObjectURL(wasmLoaderPath);
      URL.revokeObjectURL(wasmBinaryPath);
    }
  }
  return {features, probabilities, recognize, loadDetector, labels};
})();

if (typeof module !== 'undefined') module.exports = Sibi;
