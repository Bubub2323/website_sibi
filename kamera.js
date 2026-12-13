'use strict';
const byId = id => document.getElementById(id);
const video = byId('camera'), start = byId('start'), stop = byId('stop');
const mirror = byId('mirror'), statusLine = byId('status');
const frame = document.createElement('canvas');
const context = frame.getContext('2d', {alpha:false, willReadFrequently:true});
const localURL = 'http://127.0.0.1:8766';
const localPage = ['127.0.0.1','localhost'].includes(location.hostname) &&
  ['5500','8765','8766'].includes(location.port) && location.protocol === 'http:';
const localHint = 'WebGL tidak tersedia. Jalankan python3 server.py di folder AI_SIBI, lalu buka http://127.0.0.1:8766/.';
let request;

// MediaPipe Web needs a WebGL texture even when inference uses the CPU.
// Only local copies of the app may send pixels to the loopback helper.
async function prepareDetector() {
  const canvas = document.createElement('canvas');
  if (canvas.getContext('webgl2')) {
    try {
      const web = await Sibi.loadDetector();
      canvas.width = canvas.height = 32;
      web.detect(canvas);
      return {read: () => web.detect(frame).landmarks[0]};
    } catch (err) {
      if (!localPage) throw err;
      console.warn('MediaPipe Web gagal, mencoba Python lokal.', err);
    }
  }
  if (!localPage) throw new Error(localHint);
  const ready = await fetch(localURL + '/ready', {signal:AbortSignal.timeout(3000), redirect:'error'});
  if (!ready.ok || !(await ready.json()).sibi) throw new Error(localHint);
  return {
    local:true,
    async read(w,h,signal) {
      const response = await fetch(localURL + '/hand?w=' + w + '&h=' + h, {
        method:'POST', signal, redirect:'error', credentials:'omit',
        headers:{'Content-Type':'application/octet-stream'},
        body:context.getImageData(0,0,w,h).data
      });
      if (!response.ok) throw new Error('Deteksi tangan gagal');
      return response.json();
    }
  };
}
let detector, stream, job = 0, tick = 0, previous = '', repeats = 0;
const guide = byId('guide');
for (const button of document.querySelectorAll('[data-guide]')) {
  button.onclick = () => guide.showModal();
}
byId('close').onclick = () => guide.close();
guide.onclick = e => {
  const bounds = guide.getBoundingClientRect();
  if (e.target === guide && (e.clientX < bounds.left || e.clientX > bounds.right ||
      e.clientY < bounds.top || e.clientY > bounds.bottom)) guide.close();
};
for (const letter of 'ABCDEFGHIKLMNOPQRSTUVWXY') {
  const item = document.createElement('span');
  item.textContent = letter;
  byId('alphabet').append(item);
}
const ranks = Array.from({length:3}, () => {
  const row = document.createElement('li');
  row.innerHTML = '<span></span><div class="bar"><span></span></div><span></span>';
  byId('scores').append(row);
  return row;
});

function text(id, value) {
  const el = byId(id);
  if (el.textContent !== value) el.textContent = value;
}

function reset(hint = 'Belum ada prediksi') {
  previous = '';
  repeats = 0;
  text('letter', '—');
  text('hint', hint);
  byId('letter').classList.remove('found');
  byId('ranking').hidden = true;
  byId('tips').hidden = false;
}

function showPrediction(top) {
  if (!top.length) {
    reset('Tangan belum terdeteksi');
    return;
  }
  const {label,score} = top[0];
  repeats = previous === label ? repeats + 1 : 1;
  previous = label;
  // Same display criteria as the Colab camera. Scores are model votes.
  const confident = score >= 0.45 && score - top[1].score >= 0.10;
  const stable = confident && repeats >= 2;
  text('letter', stable ? label : '—');
  byId('letter').classList.toggle('found', stable);
  text('hint', stable ? 'Huruf terdeteksi' : confident ? 'Tahan sebentar…' : 'Belum yakin. Coba ubah sudut tangan.');
  byId('ranking').hidden = false;
  byId('tips').hidden = true;
  top.forEach(({label, score}, i) => {
    const row = ranks[i];
    const percent = (score * 100).toFixed(1);
    row.firstElementChild.textContent = label;
    row.querySelector('.bar span').style.width = percent + '%';
    row.lastElementChild.textContent = percent.replace('.', ',') + '%';
  });
}

function closeCamera(message = 'Kamera dihentikan.') {
  job++;
  request?.abort();
  clearTimeout(tick);
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  frame.width = 0;
  byId('placeholder').hidden = false;
  text('badge', 'Pratinjau kamera');
  text('start-label', 'Mulai kamera');
  start.disabled = !detector;
  stop.disabled = true;
  reset();
  statusLine.textContent = message;
}

async function loop(id) {
  if (job !== id) return;
  try {
    if (!stream?.active) return closeCamera('Kamera terputus. Coba lagi.');
    if (video.readyState >= 2 && video.videoWidth && video.videoHeight) {
      const w = Math.min(640, video.videoWidth);
      const h = Math.round(w * video.videoHeight / video.videoWidth);
      if (frame.width !== w || frame.height !== h) {
        frame.width = w;
        frame.height = h;
      }
      // The preview is always mirrored. Only flip model input on request.
      context.setTransform(mirror.checked ? -1 : 1, 0, 0, 1, mirror.checked ? w : 0, 0);
      context.drawImage(video, 0, 0, w, h);
      const points = await detector.read(w,h,request.signal);
      if (job !== id) return;
      showPrediction(Sibi.recognize(points, w, h));
    } else reset('Menunggu gambar…');
    tick = setTimeout(() => loop(id), 115);
  } catch (err) {
    if (job !== id) return;
    console.error(err);
    closeCamera(detector.local ? 'Koneksi Python terputus. Jalankan python3 server.py lalu coba lagi.'
      : 'Gambar gagal diproses. Muat ulang halaman untuk mencoba lagi.');
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    statusLine.textContent = 'Kamera tidak tersedia. Buka halaman ini di Brave melalui localhost atau HTTPS.';
    return;
  }
  const id = ++job;
  start.disabled = true;
  stop.disabled = false;
  text('start-label', 'Membuka kamera…');
  statusLine.textContent = 'Menunggu izin kamera…';
  try {
    const s = await navigator.mediaDevices.getUserMedia({
      video: {facingMode:'user', width:{ideal:640}, height:{ideal:480}}, audio:false
    });
    if (job !== id) {
      s.getTracks().forEach(track => track.stop());
      return;
    }
    stream = s;
    request = new AbortController();
    video.srcObject = s;
    s.getVideoTracks()[0].onended = () => {
      if (job === id) closeCamera('Kamera terputus. Coba lagi.');
    };
    await video.play();
    if (job !== id) return;
    byId('placeholder').hidden = true;
    text('badge','Kamera aktif');
    text('start-label','Mulai kamera');
    statusLine.textContent = 'Tunjukkan satu tangan dan tahan sebentar.';
    loop(id);
  } catch (err) {
    if (job !== id) return;
    closeCamera(err.name === 'NotAllowedError'
      ? 'Akses kamera ditolak. Izinkan kamera di pengaturan browser, lalu coba lagi.'
      : err.name === 'NotFoundError' ? 'Kamera tidak ditemukan. Sambungkan kamera lalu coba lagi.'
      : 'Kamera tidak dapat dibuka. Tutup aplikasi lain yang memakainya dan coba lagi.');
  }
}

async function initialize() {
  start.disabled = true;
  try {
    detector = await prepareDetector();
    start.onclick = startCamera;
    text('start-label','Mulai kamera');
    statusLine.textContent = detector.local ? 'Model siap di Python lokal. Klik Mulai kamera.' : 'Model siap. Klik Mulai kamera untuk mencoba.';
  } catch (err) {
    console.error(err);
    text('start-label','Coba lagi');
    start.onclick = () => location.reload();
    statusLine.textContent = localPage || err.message === localHint ? localHint : 'Model belum bisa dimuat. Pastikan semua file proyek lengkap.';
  } finally {
    start.disabled = false;
  }
}
stop.onclick = () => closeCamera();
mirror.onchange = () => reset();
window.addEventListener('pagehide', () => { if (!stop.disabled) closeCamera(); });
initialize();
