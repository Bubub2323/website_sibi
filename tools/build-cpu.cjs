// Optional rebuild from the repository root, using Node.js.
// npm install --no-save --package-lock=false --legacy-peer-deps esbuild@0.25.12 @tensorflow-models/hand-pose-detection@2.0.1 @tensorflow/tfjs-core@4.22.0 @tensorflow/tfjs-converter@4.22.0 @tensorflow/tfjs-backend-wasm@4.22.0
// node tools/build-cpu.cjs
const fs = require('node:fs');
const esbuild = require('esbuild');
const out = 'assets/cpu';
esbuild.build({
  stdin: {contents: `
    import {setBackend, ready} from '@tensorflow/tfjs-core';
    import {setWasmPaths, setThreadsCount} from '@tensorflow/tfjs-backend-wasm';
    import {load} from '@tensorflow-models/hand-pose-detection/dist/tfjs/detector';
    export async function createHands() {
      const base = new URL('.', import.meta.url).href;
      setWasmPaths(base);
      setThreadsCount(1);
      if (!await setBackend('wasm')) throw new Error('WebAssembly tidak tersedia');
      await ready();
      return load({runtime: 'tfjs', modelType: 'full', maxHands: 1,
        detectorModelUrl: base + 'detector/model.json',
        landmarkModelUrl: base + 'landmark/model.json'});
    }`, resolveDir: process.cwd()},
  bundle: true, minify: true, format: 'esm', outfile: out + '/hands.js',
  banner: {js: '// TensorFlow.js + MediaPipe Hands, modified to retain z. See NOTICE.txt.'},
  plugins: [{
    name: 'preserve-depth',
    setup(build) {
      build.onLoad({filter: /hand-pose-detection\/dist\/tfjs\/detector\.js$/}, ({path}) => {
        // The upstream public 2D keypoints discard z. SIBI needs all 63 inputs.
        const source = fs.readFileSync(path, 'utf8');
        if (!source.includes('delete keypoint.z;')) throw new Error('Check depth conversion');
        return {contents: source.replace('delete keypoint.z;', '')};
      });
    }
  }]
}).then(() => {
  const dir = 'node_modules/@tensorflow/tfjs-backend-wasm/dist';
  for (const name of fs.readdirSync(dir).filter(n => n.endsWith('.wasm'))) {
    fs.copyFileSync(dir + '/' + name, out + '/' + name);
  }
});
