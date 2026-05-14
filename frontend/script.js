// Image Caption Generator - frontend logic
const API_BASE = window.location.origin;

const fileInput = document.getElementById('fileInput');
const dropzone = document.getElementById('dropzone');
const preview = document.getElementById('preview');
const captionBtn = document.getElementById('captionBtn');
const result = document.getElementById('result');
const captionText = document.getElementById('captionText');
const modelMeta = document.getElementById('modelMeta');
const latencyMeta = document.getElementById('latencyMeta');
const errorBox = document.getElementById('error');
const errorText = document.getElementById('errorText');

let currentFile = null;

// File selection
dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

// Drag and drop
['dragenter', 'dragover'].forEach(evt => {
  dropzone.addEventListener(evt, e => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.add('dragover');
  });
});
['dragleave', 'drop'].forEach(evt => {
  dropzone.addEventListener(evt, e => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.remove('dragover');
  });
});
dropzone.addEventListener('drop', e => {
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    showError('Please select an image file.');
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showError('Image too large (max 10 MB).');
    return;
  }

  currentFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    preview.src = e.target.result;
    dropzone.classList.add('has-image');
    captionBtn.disabled = false;
    result.classList.add('hidden');
    errorBox.classList.add('hidden');
  };
  reader.readAsDataURL(file);
}

// Generate caption
captionBtn.addEventListener('click', async () => {
  if (!currentFile) return;

  const formData = new FormData();
  formData.append('image', currentFile);

  captionBtn.disabled = true;
  captionBtn.innerHTML = '<span class="loading"></span>Generating...';
  errorBox.classList.add('hidden');
  result.classList.add('hidden');

  try {
    const res = await fetch(`${API_BASE}/caption`, {
      method: 'POST',
      body: formData
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    captionText.textContent = data.caption;
    modelMeta.textContent = `model: ${data.model}`;
    latencyMeta.textContent = `${data.latency_ms.toFixed(0)} ms`;
    result.classList.remove('hidden');
  } catch (err) {
    showError(err.message);
  } finally {
    captionBtn.disabled = false;
    captionBtn.textContent = 'Generate Caption';
  }
});

function showError(msg) {
  errorText.textContent = msg;
  errorBox.classList.remove('hidden');
  result.classList.add('hidden');
}
