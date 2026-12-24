// STT Test Page JavaScript
// Isolated testing for Speech-to-Text functionality

const WS_URL_BASE = `${window.location.protocol === 'https:' ? 'wss' : 'ws'}://${window.location.host}/ws`;
let websocket = null;
let audioContext = null;
let audioStream = null;
let audioWorkletNode = null;
let analyser = null;
let micSource = null;

const initBtn = document.getElementById('initBtn');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const statusDiv = document.getElementById('status');
const transcriptContainer = document.getElementById('transcriptContainer');
const micLevelFill = document.getElementById('micLevelFill');

let isListening = false;
let transcriptCount = 0;

async function getGuestToken() {
    const existing = localStorage.getItem('userToken') || localStorage.getItem('bp_token');
    if (existing) return existing;
    const res = await fetch('/api/guest', { method: 'POST' });
    if (!res.ok) throw new Error(`Auth failed (${res.status})`);
    const data = await res.json();
    const token = data.token || data.access_token || '';
    if (token) {
        try {
            localStorage.setItem('userToken', token);
            localStorage.setItem('bp_token', token);
        } catch (_) {}
    }
    return token;
}

// Initialize models
initBtn.addEventListener('click', async () => {
    console.log('Initializing models...');
    setStatus('Initializing models...', 'processing');

    try {
        const token = await getGuestToken();
        const headers = token ? { Authorization: `Bearer ${token}` } : {};
        const response = await fetch('/initialize?source_lang=en&target_lang=sk&tts_model_choice=piper', {
            method: 'POST',
            headers
        });

        const result = await response.json();
        console.log('Initialization result:', result);

        if (result.status === 'success') {
            setStatus('Models initialized. Ready to start.', 'idle');
            initBtn.disabled = true;
            startBtn.disabled = false;
        } else {
            setStatus('Initialization failed: ' + (result.message || 'Unknown error'), 'idle');
        }
    } catch (error) {
        console.error('Initialization error:', error);
        setStatus('Initialization error: ' + error.message, 'idle');
    }
});

// Start listening
startBtn.addEventListener('click', async () => {
    console.log('Starting audio capture...');
    setStatus('Starting microphone...', 'processing');

    try {
        // Get microphone access
        audioStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                echoCancellation: false,
                noiseSuppression: false,
                autoGainControl: true
            }
        });

        console.log('Microphone access granted');

        // Create audio context at native device rate; audio-processor.js downsamples cleanly to 16 kHz
        audioContext = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });

        console.log('AudioContext created with sample rate:', audioContext.sampleRate);

        // Load AudioWorklet
        await audioContext.audioWorklet.addModule('/ui/live-speech/audio-processor.js');
        console.log('AudioWorklet loaded');

        // Create audio processing chain
        micSource = audioContext.createMediaStreamSource(audioStream);
        analyser = audioContext.createAnalyser();
        analyser.fftSize = 2048;

        audioWorkletNode = new AudioWorkletNode(audioContext, 'audio-processor');

        // Handle audio data from worklet
        audioWorkletNode.port.onmessage = (event) => {
            const audioData = event.data;
            const audioDataFloat32 = new Float32Array(audioData);

            // Send to backend via WebSocket
            if (websocket && websocket.readyState === WebSocket.OPEN) {
                websocket.send(audioDataFloat32.buffer);
            }
        };

        const gainNode = audioContext.createGain();
        gainNode.gain.value = 1.0;
        const silentOut = audioContext.createGain();
        silentOut.gain.value = 0;

        // Connect audio chain: Source -> Gain -> Analyser -> Worklet -> Silent destination
        micSource.connect(gainNode);
        gainNode.connect(analyser);
        analyser.connect(audioWorkletNode);
        audioWorkletNode.connect(silentOut);
        silentOut.connect(audioContext.destination);

        // Start mic level visualization
        startMicLevelVisualization();

        // Connect WebSocket with session token
        await connectWebSocket();

        isListening = true;
        setStatus('Listening... Speak now!', 'listening');
        startBtn.disabled = true;
        stopBtn.disabled = false;

    } catch (error) {
        console.error('Error starting audio capture:', error);
        setStatus('Error: ' + error.message, 'idle');
    }
});

// Stop listening
stopBtn.addEventListener('click', () => {
    console.log('Stopping audio capture...');
    stopAudioCapture();
    setStatus('Stopped', 'idle');
    startBtn.disabled = false;
    stopBtn.disabled = true;
});

// Connect WebSocket
async function connectWebSocket() {
    let token = '';
    try {
        token = await getGuestToken();
    } catch (e) {
        setStatus('Auth error: ' + e.message, 'idle');
        return;
    }
    const wsUrl = token ? `${WS_URL_BASE}?token=${encodeURIComponent(token)}` : WS_URL_BASE;
    console.log('Connecting to WebSocket:', wsUrl);
    websocket = new WebSocket(wsUrl);

    websocket.onopen = () => {
        console.log('WebSocket connected');
        websocket.send(JSON.stringify({ type: 'config_update', source_lang: 'en', target_lang: 'sk' }));
        websocket.send(JSON.stringify({ type: 'start' }));
    };

    websocket.onmessage = (event) => {
        if (typeof event.data === 'string') {
            const message = JSON.parse(event.data);
            console.log('Received message:', message);

            if (message.type === 'transcription_result') {
                addTranscript(message.transcribed, message.language || 'en');
            } else if (message.type === 'error') {
                setStatus('Error: ' + (message.message || 'Unknown'), 'idle');
            }
        }
    };

    websocket.onerror = (error) => {
        console.error('WebSocket error:', error);
        setStatus('WebSocket error', 'idle');
    };

    websocket.onclose = () => {
        console.log('WebSocket closed');
    };
}

// Stop audio capture
function stopAudioCapture() {
    if (audioWorkletNode) {
        audioWorkletNode.disconnect();
        audioWorkletNode = null;
    }

    if (analyser) {
        analyser.disconnect();
        analyser = null;
    }

    if (micSource) {
        micSource.disconnect();
        micSource = null;
    }

    if (audioStream) {
        audioStream.getTracks().forEach(track => track.stop());
        audioStream = null;
    }

    if (audioContext) {
        audioContext.close().catch(() => {});
        audioContext = null;
    }

    if (websocket) {
        if (websocket.readyState === WebSocket.OPEN) {
            try { websocket.send(JSON.stringify({ type: 'stop' })); } catch (_) {}
        }
        websocket.close();
        websocket = null;
    }

    isListening = false;
    micLevelFill.style.width = '0%';
}

// Add transcript to UI
function addTranscript(text, language) {
    transcriptCount++;

    // Remove empty state if present
    const emptyState = transcriptContainer.querySelector('.empty-state');
    if (emptyState) {
        emptyState.remove();
    }

    // Create transcript item
    const item = document.createElement('div');
    item.className = 'transcript-item';

    const time = new Date().toLocaleTimeString();
    const timeDiv = document.createElement('div');
    timeDiv.className = 'transcript-time';
    timeDiv.textContent = `#${transcriptCount} - ${time} - ${language}`;

    const textDiv = document.createElement('div');
    textDiv.className = 'transcript-text';
    textDiv.textContent = text;

    item.appendChild(timeDiv);
    item.appendChild(textDiv);

    // Add to container (newest at top)
    transcriptContainer.insertBefore(item, transcriptContainer.firstChild);

    console.log(`Transcript #${transcriptCount}:`, text);
}

// Set status
function setStatus(message, type) {
    statusDiv.textContent = 'Status: ' + message;
    statusDiv.className = 'stt-status ' + type;
}

// Mic level visualization
function startMicLevelVisualization() {
    const dataArray = new Uint8Array(analyser.frequencyBinCount);

    function updateLevel() {
        if (!isListening || !analyser) return;

        analyser.getByteTimeDomainData(dataArray);

        // Calculate RMS
        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) {
            const normalized = (dataArray[i] - 128) / 128;
            sum += normalized * normalized;
        }
        const rms = Math.sqrt(sum / dataArray.length);

        // Scale to percentage (0-100%)
        const level = Math.min(100, rms * 200);
        micLevelFill.style.width = level + '%';

        requestAnimationFrame(updateLevel);
    }

    updateLevel();
}

console.log('STT Test Page loaded');
