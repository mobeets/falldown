class WSLogger {
  constructor(url, reconnectInterval = 2000, maxBufferSize = 5000, batchInterval = 500) {
    this.url = url;
    this.reconnectInterval = reconnectInterval;
    this.maxBufferSize = maxBufferSize;
    this.socket = null;

    this.buffer = [];       // immediate events when WS down
    this.batchQueue = [];   // batched events
    this.batchInterval = batchInterval;
    const randomBytes = new Uint8Array(16);
    window.crypto.getRandomValues(randomBytes);
    this.sessionKey = Array.from(randomBytes, byte => byte.toString(16).padStart(2, "0")).join("");
    const params = new URLSearchParams(window.location.search);
    const code = [params.get("participantCode"), params.get("participantId")]
      .find(value => value?.length === 3 && /^[a-z]{3}$/i.test(value));
    this.participantCode = code?.toUpperCase();
    this.pendingSnapshot = null;

    this.connect();
    this._startBatching();
  }

  connect() {
    try {
      this.socket = new WebSocket(this.url);
    } catch (err) {
      console.error("WebSocket failed to construct:", err);
      setTimeout(() => this.connect(), this.reconnectInterval);
      return;
    }

    this.socket.onopen = () => {
      console.log("WebSocket connected");

      this.socket.send(JSON.stringify({
        type: "set_session",
        session_key: this.sessionKey,
        participant_code: this.participantCode
      }));

      this.flushAll();
    };

    this.socket.onclose = () => {
      console.warn(`WebSocket disconnected, reconnecting in ${this.reconnectInterval} ms`);
      setTimeout(() => this.connect(), this.reconnectInterval);
    };

    this.socket.onerror = (err) => {
      console.error("WebSocket error:", err);
      try { this.socket.close(); } catch (_) {}
    };
  }

  log(type, payload = {}, batchable = false, callback) {
    // if batchable is false and callback is a function, we call the callback right after sending
    const evt = {
      type,
      t_wall: Date.now(),
      t_sketch: performance.now(),
      payload: payload
    };
    console.log(evt);

    if (batchable) {
      this._enqueueBatch(evt);
    } else {
      try {
        if (this.socket && this.socket.readyState === WebSocket.OPEN) {
          this.socket.send(JSON.stringify(evt));
          if (typeof callback === "function") callback();
        } else {
          this._enqueue(evt);
        }
      } catch (err) {
        console.warn("Failed to send WebSocket message, buffering instead", err);
        this._enqueue(evt);
      }
    }
  }

  // Internal enqueue for immediate/buffered events
  _enqueue(evt) {
    this.buffer.push(evt);
    if (this.buffer.length > this.maxBufferSize) {
      console.error('Dropping logs due to maxBufferSize!');
      this.buffer.shift();
    }
  }

  // Internal enqueue for batchable events
  _enqueueBatch(evt) {
    this.batchQueue.push(evt);
    if (this.batchQueue.length > this.maxBufferSize) {
      // drop oldest batchable events
      console.error('Dropping logs due to maxBufferSize!');
      this.batchQueue.shift();
    }
  }

  // flush immediate buffer
  flushBuffer() {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return;

    while (this.buffer.length > 0) {
      const evt = this.buffer.shift();
      try {
        this.socket.send(JSON.stringify(evt));
      } catch (err) {
        console.warn("Failed to flush buffered message, re-queuing", err);
        this._enqueue(evt);
        break;
      }
    }
  }

  flushAll() {
    // Flush immediate events
    this.flushBuffer();

    // Flush batched events if socket is open
    if (this.batchQueue.length > 0 && this.socket && this.socket.readyState === WebSocket.OPEN) {
      const batchEvent = {
        type: "batch",
        t_wall: Date.now(),
        t_sketch: performance.now(),
        events: this.batchQueue
      };
      try {
        this.socket.send(JSON.stringify(batchEvent));
        this.batchQueue = [];
      } catch (err) {
        console.warn("Failed to flush all batch events", err);
        // keep batchQueue so events are not lost
      }
    }
    this._flushSnapshot();
  }

  saveJson(finalObject) {
    this.pendingSnapshot = JSON.stringify({
      type: "save_json",
      contents: JSON.stringify(finalObject)
    });
    this._flushSnapshot();
  }

  _flushSnapshot() {
    if (!this.pendingSnapshot || !this.socket || this.socket.readyState !== WebSocket.OPEN) return;

    try {
      this.socket.send(this.pendingSnapshot);
      this.pendingSnapshot = null;
    } catch (err) {
      console.warn("Failed to send JSON snapshot, keeping it for reconnect", err);
    }
  }

  // batching logic
  _startBatching() {
    setInterval(() => {
      if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return;
      if (this.batchQueue.length === 0) return;

      const batchEvent = {
        type: "batch",
        t_wall: Date.now(),
        t_sketch: performance.now(),
        events: this.batchQueue
      };

      try {
        this.socket.send(JSON.stringify(batchEvent));
        this.batchQueue = [];
      } catch (err) {
        console.warn("Failed to send batch, keeping events", err);
      }
    }, this.batchInterval);
  }
}

// global instance
const wsUrl = `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws`;
window.wsLogger = new WSLogger(wsUrl);

// Call at the end of the sketch, or on page unload
window.addEventListener("beforeunload", () => {
  if (window.wsLogger) window.wsLogger.flushAll();
});
