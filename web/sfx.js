/* Meme Booth — Zero-Dependency Web Audio Soundboard + Optional Custom Pack SFX */
(() => {
  const SOUND_PROFILE_BY_MEME = {
    // Deep dramatic bass boom
    the_rock_eyebrow: "boom",
    megamind_no_bitches: "boom",
    absolute_cinema: "boom",
    wakanda_forever: "boom",
    shaq_timeout: "boom",
    stop_you_right_there: "boom",
    monkey_absolute_cinema: "boom",
    monkey_demonic: "boom",
    monkey_angry: "boom",
    monkey_middle_finger: "boom",

    // Shock / reveal chord
    surprised_pikachu: "shock",
    shocked_black_guy: "shock",
    monkey_shocked: "shock",
    monkey_side_eye: "shock",
    monkey_puppet: "shock",

    // Bright idea / approval ding
    roll_safe: "ding",
    thinking_monkey: "ding",
    erm_actually: "ding",
    gareth_bale_heart: "ding",
    monkey_thinking: "ding",
    monkey_idea: "ding",
    thumbs_up_cat: "ding",
    monkey_thumbs_up: "ding",
    success_kid: "ding",

    // Soft filtered shush
    shushing: "shush",
    monkey_shushing: "shush",

    // Comedic downward glide
    disappointed_fan: "bruh",
    thumbs_down_cat: "bruh",
    hide_the_pain_harold: "bruh",
    monkey_holding_cup: "bruh",
    speed_trying_not_to_laugh: "bruh",
    monkey_speed_laugh: "bruh",
    monkey_tongue_out: "bruh",

    // Playful pop
    peace_out: "pop",
    monkey_peace_out: "pop",
    chill_guy: "pop",
    khaby_lame: "pop",
    leo_pointing: "pop",
    trade_offer: "pop",
    one_does_not_simply: "pop",
    six_seven_kid: "six_seven",
    monkey_shy_polite: "pop",
    monkey_holding_phone: "pop",
    monkey_winking: "pop",
  };

  class MemeSoundboard {
    constructor() {
      this.enabled = false;
      this.volume = 0.65;
      this.cooldownMs = 620;
      this._ctx = null;
      this._lastPlayAt = 0;
      this._activeAudio = null;
      this._playSeq = 0;
      this._pendingLoop = false;
      this._customCache = new Map(); // key: `${packId}/${memeId}` -> url | false
    }

    _ensureContext() {
      if (!this._ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return null;
        this._ctx = new AudioCtx();
      }
      if (this._ctx.state === "suspended") {
        this._ctx.resume().catch(() => {});
      }
      return this._ctx;
    }

    setEnabled(flag) {
      this.enabled = Boolean(flag);
      if (this.enabled) {
        this._ensureContext();
        this.playSynth("ding", 0.45);
      } else {
        this.stop();
      }
      return this.enabled;
    }

    stop() {
      this._playSeq += 1;
      this._pendingLoop = false;
      if (this._activeAudio) {
        this._activeAudio.pause();
        this._activeAudio.currentTime = 0;
        this._activeAudio = null;
      }
    }

    stopLoop() {
      if ((this._activeAudio && this._activeAudio.loop) || this._pendingLoop) {
        this.stop();
      }
    }

    toggle() {
      return this.setEnabled(!this.enabled);
    }

    setVolume(v) {
      this.volume = Math.max(0, Math.min(1, Number(v) || 0));
    }

    async _playUrl(url, loop = false, seq = this._playSeq) {
      try {
        if (seq !== this._playSeq || !this.enabled) return true;
        if (this._activeAudio) {
          this._activeAudio.pause();
          this._activeAudio.currentTime = 0;
        }
        const audio = new Audio(url);
        audio.loop = Boolean(loop);
        audio.volume = this.volume;
        this._activeAudio = audio;
        await audio.play();
        if (seq !== this._playSeq || !this.enabled) {
          audio.pause();
          audio.currentTime = 0;
          if (this._activeAudio === audio) this._activeAudio = null;
          return true;
        }
        return true;
      } catch (_) {
        return false;
      }
    }

    async _tryCustomClip(packId, memeId, loop = false, seq = this._playSeq) {
      if (!packId || !memeId) return false;
      const cacheKey = `${packId}/${memeId}`;
      const cached = this._customCache.get(cacheKey);
      if (cached === false) return false;
      if (typeof cached === "string") {
        return this._playUrl(cached, loop, seq);
      }
      for (const ext of ["mp3", "wav", "ogg"]) {
        const url = `/packs/${encodeURIComponent(packId)}/sfx/${encodeURIComponent(memeId)}.${ext}`;
        try {
          const resp = await fetch(url, { method: "HEAD" });
          if (resp.ok) {
            this._customCache.set(cacheKey, url);
            return this._playUrl(url, loop, seq);
          }
        } catch (_) {}
      }
      this._customCache.set(cacheKey, false);
      return false;
    }

    playMeme(packId, memeId, profileHint, options = {}) {
      if (!this.enabled || !memeId) return;
      const loop = Boolean(options && options.loop);
      this.stopLoop();
      const now = performance.now();
      if (!loop && now - this._lastPlayAt < this.cooldownMs) return;
      this._lastPlayAt = now;
      const seq = ++this._playSeq;
      this._pendingLoop = loop;
      const profile = profileHint || SOUND_PROFILE_BY_MEME[memeId] || "pop";
      this._tryCustomClip(packId, memeId, loop, seq).then((playedCustom) => {
        if (!playedCustom && seq === this._playSeq && this.enabled) {
          this.playSynth(profile);
        }
      });
    }

    playTick() {
      if (!this.enabled) return;
      this.playSynth("tick", 0.55);
    }

    playShutter() {
      if (!this.enabled) return;
      this.playSynth("shutter", 0.85);
    }

    playComplete() {
      if (!this.enabled) return;
      this.playSynth("complete", 0.75);
    }

    playSynth(kind, gainScale = 1.0) {
      const ctx = this._ensureContext();
      if (!ctx) return;
      const t0 = ctx.currentTime;
      const vol = Math.max(0.01, this.volume * gainScale * 0.45);

      if (kind === "boom") {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(145, t0);
        osc.frequency.exponentialRampToValueAtTime(36, t0 + 0.34);
        gain.gain.setValueAtTime(vol * 1.4, t0);
        gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.38);
        osc.connect(gain).connect(ctx.destination);
        osc.start(t0);
        osc.stop(t0 + 0.4);
        return;
      }

      if (kind === "shock") {
        [330, 440, 587.3].forEach((freq, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = "triangle";
          osc.frequency.setValueAtTime(freq, t0 + idx * 0.03);
          osc.frequency.exponentialRampToValueAtTime(freq * 1.18, t0 + 0.24);
          gain.gain.setValueAtTime(vol * 0.5, t0 + idx * 0.03);
          gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.3);
          osc.connect(gain).connect(ctx.destination);
          osc.start(t0 + idx * 0.03);
          osc.stop(t0 + 0.32);
        });
        return;
      }

      if (kind === "ding") {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(880, t0);
        osc.frequency.exponentialRampToValueAtTime(1318.5, t0 + 0.09);
        gain.gain.setValueAtTime(vol * 0.8, t0);
        gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.32);
        osc.connect(gain).connect(ctx.destination);
        osc.start(t0);
        osc.stop(t0 + 0.34);
        return;
      }

      if (kind === "shush") {
        const len = Math.floor(ctx.sampleRate * 0.28);
        const buf = ctx.createBuffer(1, len, ctx.sampleRate);
        const data = buf.getChannelData(0);
        for (let i = 0; i < len; i++) data[i] = (Math.random() * 2 - 1) * 0.7;
        const src = ctx.createBufferSource();
        src.buffer = buf;
        const filter = ctx.createBiquadFilter();
        filter.type = "bandpass";
        filter.frequency.setValueAtTime(2600, t0);
        filter.Q.value = 2.4;
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(0.001, t0);
        gain.gain.linearRampToValueAtTime(vol * 0.7, t0 + 0.06);
        gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.28);
        src.connect(filter).connect(gain).connect(ctx.destination);
        src.start(t0);
        return;
      }

      if (kind === "bruh") {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(240, t0);
        osc.frequency.exponentialRampToValueAtTime(108, t0 + 0.32);
        const lp = ctx.createBiquadFilter();
        lp.type = "lowpass";
        lp.frequency.setValueAtTime(750, t0);
        gain.gain.setValueAtTime(vol * 0.65, t0);
        gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.35);
        osc.connect(lp).connect(gain).connect(ctx.destination);
        osc.start(t0);
        osc.stop(t0 + 0.37);
        return;
      }

      if (kind === "tick") {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(720, t0);
        gain.gain.setValueAtTime(vol * 0.7, t0);
        gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.06);
        osc.connect(gain).connect(ctx.destination);
        osc.start(t0);
        osc.stop(t0 + 0.07);
        return;
      }

      if (kind === "shutter") {
        const len = Math.floor(ctx.sampleRate * 0.09);
        const buf = ctx.createBuffer(1, len, ctx.sampleRate);
        const data = buf.getChannelData(0);
        for (let i = 0; i < len; i++) data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.22));
        const src = ctx.createBufferSource();
        src.buffer = buf;
        const hp = ctx.createBiquadFilter();
        hp.type = "highpass";
        hp.frequency.setValueAtTime(1200, t0);
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(vol * 1.1, t0);
        gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.09);
        src.connect(hp).connect(gain).connect(ctx.destination);
        src.start(t0);
        return;
      }

      if (kind === "six_seven") {
        // Two bouncy alternating notes ("six-seven!") with punchy sub-bass drop
        const notes = [
          { freq: 392.0, end: 440.0, t: 0.0, dur: 0.16 },
          { freq: 523.25, end: 349.23, t: 0.17, dur: 0.28 },
        ];
        notes.forEach((n) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = "triangle";
          osc.frequency.setValueAtTime(n.freq, t0 + n.t);
          osc.frequency.exponentialRampToValueAtTime(n.end, t0 + n.t + n.dur);
          gain.gain.setValueAtTime(vol * 1.1, t0 + n.t);
          gain.gain.exponentialRampToValueAtTime(0.001, t0 + n.t + n.dur + 0.03);
          osc.connect(gain).connect(ctx.destination);
          osc.start(t0 + n.t);
          osc.stop(t0 + n.t + n.dur + 0.05);
        });
        return;
      }

      if (kind === "complete") {
        [523.25, 659.25, 783.99, 1046.5].forEach((freq, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = "triangle";
          const st = t0 + idx * 0.07;
          osc.frequency.setValueAtTime(freq, st);
          gain.gain.setValueAtTime(vol * 0.65, st);
          gain.gain.exponentialRampToValueAtTime(0.001, st + 0.24);
          osc.connect(gain).connect(ctx.destination);
          osc.start(st);
          osc.stop(st + 0.26);
        });
        return;
      }

      // Default: crisp playful pop
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(340, t0);
      osc.frequency.exponentialRampToValueAtTime(760, t0 + 0.09);
      gain.gain.setValueAtTime(vol * 0.85, t0);
      gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.14);
      osc.connect(gain).connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + 0.16);
    }
  }

  window.MemeSfx = new MemeSoundboard();
})();
