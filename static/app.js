const $ = (id) => document.getElementById(id);
let docId = null;
let history = [];
const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));

function message(role, text = '') {
  const node = document.createElement('article');
  node.className = `message ${role}`;
  node.textContent = text;
  $('messages').appendChild(node);
  node.scrollIntoView({behavior: 'smooth'});
  return node;
}

async function checkHealth() {
  try {
    const response = await fetch('/health');
    const data = await response.json();
    $('health').textContent = data.status === 'ok' ? '服务正常' : '组件异常';
    $('health').classList.toggle('ok', data.status === 'ok');
  } catch { $('health').textContent = '服务离线'; }
}

async function upload() {
  const file = $('file').files[0];
  if (!file) return;
  $('upload').disabled = true;
  $('upload-status').textContent = '正在上传…';
  try {
    const body = new FormData();
    body.append('file', file);
    const response = await fetch('/api/upload', {method: 'POST', body});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || '上传失败');
    docId = data.doc_id;
    await pollStatus(docId);
  } catch (error) { $('upload-status').textContent = error.message; }
  finally { $('upload').disabled = false; }
}

async function pollStatus(id) {
  for (;;) {
    const response = await fetch(`/api/documents/${encodeURIComponent(id)}/status`);
    const data = await response.json();
    $('upload-status').textContent = `${data.filename} · ${data.status}${data.chunk_count ? ` · ${data.chunk_count} chunks` : ''}`;
    if (data.status === 'READY') { $('send').disabled = false; return; }
    if (data.status === 'FAILED') throw new Error(data.error || '索引失败');
    await new Promise((resolve) => setTimeout(resolve, 700));
  }
}

function parseEvents(buffer, onEvent) {
  const frames = buffer.split('\n\n');
  const rest = frames.pop();
  frames.forEach((frame) => {
    const event = frame.match(/^event: (.+)$/m)?.[1];
    const raw = frame.match(/^data: (.+)$/m)?.[1];
    if (event && raw) onEvent(event, JSON.parse(raw));
  });
  return rest;
}

async function ask(event) {
  event.preventDefault();
  const question = $('question').value.trim();
  if (!question || !docId) return;
  message('user', question);
  $('question').value = '';
  $('send').disabled = true;
  const answerNode = message('assistant', '');
  try {
    const response = await fetch('/api/chat/stream', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question, doc_id: docId, history})
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.error || '请求失败');
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let answer = '';
    const onEvent = (type, data) => {
      if (type === 'answer') { answer += data.content; answerNode.textContent = answer; }
      if (type === 'citations') {
        const sources = document.createElement('div');
        sources.className = 'sources';
        sources.innerHTML = '<strong>Sources</strong>' + data.items.map((item, index) => `<details><summary>[${index + 1}] ${escapeHtml(item.filename)} · ${item.page ? `第 ${item.page} 页` : '无页码'}</summary><p>${escapeHtml(item.text)}</p></details>`).join('');
        answerNode.appendChild(sources);
      }
    };
    for (;;) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
      buffer = parseEvents(buffer, onEvent);
      if (done) break;
    }
    history.push({role: 'user', content: question}, {role: 'assistant', content: answer});
    history = history.slice(-12);
  } catch (error) { answerNode.textContent = `请求失败：${error.message}`; }
  finally { $('send').disabled = false; }
}

$('upload').addEventListener('click', upload);
$('chat-form').addEventListener('submit', ask);
checkHealth();
