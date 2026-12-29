/* =====================================================================
   GreenMind Isolated Cinematic Intro Engine (intro.js)
   Combines the 5-scene opening (black screen -> green awakening ->
   nature cinematography -> WebGL 3D Earth + Fresnel atmosphere ->
   GreenMind identity & zoom transition) with graceful 2D fallback
   and complete GPU/timer disposal upon finish or skip.
   ===================================================================== */
(function (global) {
  'use strict';

  const ASSETS = [
    'assets/cinematic-1.jpg',
    'assets/cinematic-2.jpg',
    'assets/cinematic-3.jpg',
    'assets/cinematic-4.jpg',
    'assets/cinematic-5.jpg',
    'assets/cinematic-6.jpg',
    'assets/cinematic-7.jpg',
    'assets/cinematic-8.jpg'
  ];

  const W = 1494;
  const H = 996;
  const TOTAL_SEC = 27.0;
  const G = 360;

  const BEATS = [
    { a: 0.5,  b: 4.2,  k: 'A LIVING PLANET',            v: 'Every choice leaves a footprint.' },
    { a: 4.4,  b: 8.7,  k: 'NATURE IN BALANCE',          v: 'A world worth protecting.' },
    { a: 8.8,  b: 12.2, k: 'INTELLIGENCE MEETS NATURE',  v: 'See waste differently.' },
    { a: 12.3, b: 16.2, k: 'POWERED BY POSSIBILITY',     v: 'Small actions. Smarter decisions.' },
    { a: 22.0, b: 24.1, k: 'A GREENER WORLD STARTS HERE', v: 'Welcome to GreenMind.' }
  ];

  const cl = (v) => Math.max(0, Math.min(1, v));
  const ease = (v) => {
    v = cl(v);
    return v * v * v * (v * (v * 6 - 15) + 10);
  };
  const out = (v) => 1 - Math.pow(1 - cl(v), 4);
  const rnd = (i) => {
    const v = Math.sin(i * 127.1) * 43758.5;
    return v - Math.floor(v);
  };

  const state = {
    active: false,
    done: false,
    raf: null,
    start: undefined,
    activeBeat: -1,
    captionTimer: null,
    exitTimer: null,
    images: null,
    parts: null,
    tex: null,
    buf: null,
    bctx: null,
    gc: null,
    gx: null,
    outImageData: null,
    sphereMap: null,
    glEarth: null,
    splashEl: null,
    cvEl: null,
    ctx: null,
    captionEl: null,
    eyebrowEl: null,
    lineEl: null,
    onDone: null,
    initPromise: null,
    preloadPromise: null
  };

  function buildSphereLookup() {
    if (state.sphereMap) return;
    const gc = document.createElement('canvas');
    gc.width = gc.height = G;
    const gx = gc.getContext('2d');
    const outData = gx.createImageData(G, G);
    const map = [];
    for (let y = 0; y < G; y++) {
      for (let x = 0; x < G; x++) {
        const u = ((x + 0.5) / G) * 2 - 1;
        const v = ((y + 0.5) / G) * 2 - 1;
        const r = u * u + v * v;
        if (r >= 1) continue;
        const n = Math.sqrt(1 - r);
        map.push([
          (y * G + x) * 4,
          v,
          Math.sqrt(1 - v * v),
          Math.atan2(u, n),
          Math.max(0.18, Math.min(1.15, 0.3 - u * 0.45 - v * 0.45 + n * 0.7)),
          Math.pow(1 - n, 3),
          cl((1 - Math.sqrt(r)) * G / 3)
        ]);
      }
    }
    state.gc = gc;
    state.gx = gx;
    state.outImageData = outData;
    state.sphereMap = map;
  }

  /**
   * Creates an offscreen Three.js WebGL Earth (inspired by the ZIP's three-scene.js
   * Fresnel atmosphere shader, cloud shell & rim lighting) composited into Scene 4.
   * Returns null smoothly if WebGL or Three.js is unavailable.
   */
  function createThreeEarthCompositor(sourceImg) {
    if (typeof global.THREE === 'undefined') return null;
    const THREE = global.THREE;
    try {
      const size = 512;
      const renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: 'high-performance'
      });
      if (!renderer || !renderer.domElement) return null;

      renderer.setPixelRatio(1);
      renderer.setSize(size, size, false);
      if ('outputColorSpace' in renderer && THREE.SRGBColorSpace) {
        renderer.outputColorSpace = THREE.SRGBColorSpace;
      }
      if ('toneMapping' in renderer && THREE.ACESFilmicToneMapping !== undefined) {
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.15;
      }

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 40);
      camera.position.set(0, 0, 6.6);

      // Project the high-resolution Earth disk from cinematic-3.jpg into a seamless equirectangular sphere map
      const texCanvas = document.createElement('canvas');
      texCanvas.width = 512;
      texCanvas.height = 256;
      const tctx = texCanvas.getContext('2d');
      if (state.tex) {
        const eq = tctx.createImageData(512, 256);
        const dst = eq.data;
        const src = state.tex;
        const PI = Math.PI;
        for (let py = 0; py < 256; py++) {
          const lat = (0.5 - (py + 0.5) / 256) * PI;
          const v = -Math.sin(lat);
          const cosLat = Math.cos(lat);
          for (let px = 0; px < 512; px++) {
            let lon = ((px + 0.5) / 512) * 2 * PI - PI;
            // Fold back-hemisphere longitudes smoothly so continents wrap without hard seams
            if (lon > PI / 2) lon = PI - lon;
            else if (lon < -PI / 2) lon = -PI - lon;
            const u = Math.sin(lon) * cosLat;
            const sx = Math.max(0, Math.min(449, ((u * 0.93 + 1) * 225) | 0));
            const sy = Math.max(0, Math.min(449, ((v * 0.93 + 1) * 225) | 0));
            const si = (sy * 450 + sx) * 4;
            const di = (py * 512 + px) * 4;
            dst[di]     = src[si];
            dst[di + 1] = src[si + 1];
            dst[di + 2] = src[si + 2];
            dst[di + 3] = 255;
          }
        }
        tctx.putImageData(eq, 0, 0);
      } else {
        const oceanGrad = tctx.createLinearGradient(0, 0, 0, 256);
        oceanGrad.addColorStop(0, '#0a5148');
        oceanGrad.addColorStop(0.5, '#073c3b');
        oceanGrad.addColorStop(1, '#031d2c');
        tctx.fillStyle = oceanGrad;
        tctx.fillRect(0, 0, 512, 256);
      }

      const earthTexture = new THREE.CanvasTexture(texCanvas);
      if (THREE.SRGBColorSpace) earthTexture.colorSpace = THREE.SRGBColorSpace;
      earthTexture.wrapS = THREE.RepeatWrapping;

      const earthGroup = new THREE.Group();
      scene.add(earthGroup);

      const globeGeo = new THREE.SphereGeometry(1.68, 64, 64);
      const globeMat = new THREE.MeshStandardMaterial({
        map: earthTexture,
        roughness: 0.58,
        metalness: 0.08
      });
      const globeMesh = new THREE.Mesh(globeGeo, globeMat);
      earthGroup.add(globeMesh);

      const atmoGeo = new THREE.SphereGeometry(1.82, 64, 64);
      const atmoMat = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.BackSide,
        blending: THREE.AdditiveBlending,
        uniforms: { glowColor: { value: new THREE.Color('#49f39a') } },
        vertexShader: [
          'varying vec3 vNormal;',
          'varying vec3 vView;',
          'void main() {',
          '  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);',
          '  vNormal = normalize(normalMatrix * normal);',
          '  vView = normalize(-mvPosition.xyz);',
          '  gl_Position = projectionMatrix * mvPosition;',
          '}'
        ].join('\n'),
        fragmentShader: [
          'uniform vec3 glowColor;',
          'varying vec3 vNormal;',
          'varying vec3 vView;',
          'void main() {',
          '  float fresnel = pow(1.0 - max(dot(normalize(vNormal), normalize(vView)), 0.0), 2.1);',
          '  gl_FragColor = vec4(glowColor, fresnel * 0.82);',
          '}'
        ].join('\n')
      });
      const atmoMesh = new THREE.Mesh(atmoGeo, atmoMat);
      earthGroup.add(atmoMesh);

      // Subtle atmospheric rim highlight shell instead of stark wireframe grid
      const cloudGeo = new THREE.SphereGeometry(1.70, 48, 36);
      const cloudMat = new THREE.MeshBasicMaterial({
        color: '#b8ffda',
        transparent: true,
        opacity: 0.06,
        blending: THREE.AdditiveBlending
      });
      const cloudMesh = new THREE.Mesh(cloudGeo, cloudMat);
      earthGroup.add(cloudMesh);

      scene.add(new THREE.AmbientLight('#a6d8bb', 1.25));
      const keyLight = new THREE.DirectionalLight('#dcffe9', 2.8);
      keyLight.position.set(-3.2, 3.8, 5.2);
      scene.add(keyLight);
      const greenRim = new THREE.PointLight('#31ed83', 14, 14);
      greenRim.position.set(3.0, -1.6, -2.4);
      scene.add(greenRim);

      return {
        renderFrame(t) {
          globeMesh.rotation.y = t * 0.35;
          cloudMesh.rotation.y = -t * 0.14;
          const pulse = 1 + Math.sin(t * 1.45) * 0.015;
          atmoMesh.scale.setScalar(pulse);
          renderer.render(scene, camera);
          return renderer.domElement;
        },
        dispose() {
          try {
            globeGeo.dispose();
            globeMat.dispose();
            atmoGeo.dispose();
            atmoMat.dispose();
            cloudGeo.dispose();
            cloudMat.dispose();
            earthTexture.dispose();
            renderer.dispose();
            if (typeof renderer.forceContextLoss === 'function') {
              renderer.forceContextLoss();
            }
          } catch (e) {}
          texCanvas.width = 0;
          texCanvas.height = 0;
        }
      };
    } catch (err) {
      return null;
    }
  }

  function cutRegion(img, x, y, w, h, f) {
    const o = document.createElement('canvas');
    o.width = Math.round(w * W);
    o.height = Math.round(h * H);
    const g = o.getContext('2d');
    g.drawImage(img, x * W, y * H, o.width, o.height, 0, 0, o.width, o.height);
    g.globalCompositeOperation = 'destination-in';
    for (const [X, Y] of [[o.width, 0], [0, o.height]]) {
      const m = g.createLinearGradient(0, 0, X, Y);
      m.addColorStop(0, '#0000');
      m.addColorStop(f, '#000');
      m.addColorStop(1 - f, '#000');
      m.addColorStop(1, '#0000');
      g.fillStyle = m;
      g.fillRect(0, 0, o.width, o.height);
    }
    return { o, x: x * W, y: y * H };
  }

  function pic(i, a) {
    if (a <= 0 || !state.images || !state.images[i]) return;
    state.ctx.globalAlpha = cl(a);
    state.ctx.drawImage(state.images[i], 0, 0, W, H);
    state.ctx.globalAlpha = 1;
  }

  function snap() {
    state.bctx.clearRect(0, 0, W, H);
    state.bctx.drawImage(state.cvEl, 0, 0);
  }

  function glow(x, y, rx, ry, rgb, a) {
    const c = state.ctx;
    c.save();
    c.translate(x, y);
    c.scale(1, ry / rx);
    const g = c.createRadialGradient(0, 0, 0, 0, 0, rx);
    g.addColorStop(0, 'rgba(' + rgb + ',' + a + ')');
    g.addColorStop(1, 'rgba(' + rgb + ',0)');
    c.fillStyle = g;
    c.fillRect(-rx, -rx, rx * 2, rx * 2);
    c.restore();
  }

  function drawGlobe2DFallback(x, y, r, t, a) {
    if (a <= 0 || !state.tex) return;
    buildSphereLookup();
    const d = state.outImageData.data;
    const P = Math.PI;
    const tex = state.tex;
    for (let idx = 0; idx < state.sphereMap.length; idx++) {
      const entry = state.sphereMap[idx];
      const k = entry[0], v = entry[1], cs = entry[2], lon = entry[3],
            li = entry[4], rim = entry[5], al = entry[6];
      let l = ((lon + t * 0.35 + P / 2) % (2 * P) + 2 * P) % (2 * P);
      l = (l > P ? 2 * P - l : l) - P / 2;
      const j = ((((v * 0.93 + 1) * 225) | 0) * 450 + (((Math.sin(l) * cs * 0.93 + 1) * 225) | 0)) * 4;
      d[k]     = tex[j] * li + rim * 40;
      d[k + 1] = tex[j + 1] * li + rim * 190;
      d[k + 2] = tex[j + 2] * li + rim * 200;
      d[k + 3] = al * 255;
    }
    state.gx.putImageData(state.outImageData, 0, 0);
    glow(x, y, r * 1.45, r * 1.45, '80,230,200', 0.3 * a);
    state.ctx.globalAlpha = a;
    state.ctx.drawImage(state.gc, x - r, y - r, r * 2, r * 2);
    state.ctx.globalAlpha = 1;
  }

  function drawGlobe(x, y, r, t, a) {
    if (a <= 0) return;
    if (state.glEarth) {
      const glCanvas = state.glEarth.renderFrame(t);
      glow(x, y, r * 1.48, r * 1.48, '80,230,200', 0.34 * a);
      state.ctx.globalAlpha = cl(a);
      // 1.201 aligns SphereGeometry(1.68) at fov 34 / z=6.6 with target radius r
      const drawR = r * 1.201;
      state.ctx.drawImage(glCanvas, x - drawR, y - drawR, drawR * 2, drawR * 2);
      state.ctx.globalAlpha = 1;
      return;
    }
    drawGlobe2DFallback(x, y, r, t, a);
  }

  function orbit(t, a, rx, ry, speed) {
    if (a <= 0) return;
    const c = state.ctx;
    c.save();
    c.translate(754, 335);
    c.rotate(-0.2);
    c.globalCompositeOperation = 'screen';
    for (let n = 0; n < 3; n++) {
      for (let i = 0; i < 28; i++) {
        const q = t * speed + n * 2.09 - i * 0.035;
        const f = (1 - i / 28) * a * (Math.sin(q) > 0 ? 0.85 : 0.3);
        c.fillStyle = 'rgba(170,255,190,' + f + ')';
        c.beginPath();
        c.arc(Math.cos(q) * rx, Math.sin(q) * ry, 5 * (1 - i / 34), 0, 7);
        c.fill();
      }
    }
    c.restore();
  }

  function detail(n, w, h, t) {
    const c = state.ctx;
    c.save();
    c.beginPath();
    c.rect(-w * 0.42, -h * 0.38, w * 0.84, h * 0.76);
    c.clip();
    c.globalCompositeOperation = 'screen';
    const sx = ((t * 0.22 + n * 0.23) % 1.6 - 0.8) * w;
    const g = c.createLinearGradient(sx - 50, -40, sx + 50, 40);
    g.addColorStop(0, '#0000');
    g.addColorStop(0.5, '#b8ffd622');
    g.addColorStop(1, '#0000');
    c.fillStyle = g;
    c.fillRect(-w / 2, -h / 2, w, h);
    if (n === 0) glow(-w * 0.2, 0, 65, 65, '100,255,110', 0.18 + 0.13 * Math.sin(t * 2.4));
    if (n === 1) {
      const y = Math.sin(t * 1.8) * h * 0.28;
      c.fillStyle = '#9ffff0aa';
      c.fillRect(-w * 0.37, y, w * 0.25, 3);
      glow(-w * 0.245, y, 60, 18, '110,255,230', 0.45);
    }
    if (n === 2) {
      for (let i = 0; i < 4; i++) {
        const q = (t * 0.6 + i / 4) % 1;
        glow(-w * 0.34 + q * w * 0.3, h * 0.2 - q * h * 0.42, 12, 12, '210,255,140', 0.8 * Math.sin(Math.PI * q));
      }
    }
    if (n === 3) {
      for (let i = 0; i < 16; i++) {
        const q = (t * 0.22 + rnd(i)) % 1;
        glow((rnd(i + 7) - 0.5) * w * 0.55, h * 0.25 - q * h * 0.55, 6, 6, '190,255,150', 0.8 * Math.sin(Math.PI * q));
      }
    }
    c.restore();
  }

  function updateCinematicText(t) {
    if (!state.captionEl) return;
    const idx = BEATS.findIndex((x) => t >= x.a && t < x.b);
    if (idx === state.activeBeat) return;
    state.activeBeat = idx;
    if (state.captionTimer) {
      clearTimeout(state.captionTimer);
      state.captionTimer = null;
    }
    if (idx < 0) {
      state.captionEl.classList.remove('visible');
      return;
    }
    const beat = BEATS[idx];
    state.captionEl.classList.remove('visible');
    state.captionTimer = setTimeout(() => {
      if (state.activeBeat === idx && !state.done && state.captionEl) {
        if (state.eyebrowEl) state.eyebrowEl.textContent = beat.k;
        if (state.lineEl) state.lineEl.textContent = beat.v;
        state.captionEl.classList.add('visible');
      }
    }, 80);
  }

  function renderScene(t) {
    const c = state.ctx;
    const parts = state.parts;
    if (!c || !parts) return;

    updateCinematicText(t);
    c.fillStyle = '#000';
    c.fillRect(0, 0, W, H);
    c.save();

    const z = 1.015 + 0.05 * ease(t / 6) - 0.045 * ease((t - 9) / 4) + 0.012 * ease((t - 18) / 4);
    c.translate(W / 2 + Math.sin(t * 0.23) * 6, H * 0.45 + 10 * (1 - ease(t / 7)));
    c.scale(z, z);
    c.translate(-W / 2, -H * 0.45);

    // Scene 3: Forest Fade-In
    pic(0, ease(t / 3));

    // Island emerges through the waterline (3–6s)
    if (t > 3) {
      const u = ease((t - 3) / 3);
      if (u < 1) {
        c.save();
        c.beginPath();
        c.rect(0, 0, W, H * 0.77);
        c.clip();
        c.globalAlpha = cl((t - 3) / 0.8);
        c.drawImage(parts.isle.o, parts.isle.x, parts.isle.y + (1 - u) * H * 0.17);
        c.restore();
      }
      pic(1, ease((t - 5) / 1.2));
    }

    // Scene 4: Atmospheric Plate + 3D Earth Reveal (6–9s) + G Emblem Formation (9–12s)
    if (t > 6) {
      c.globalAlpha = ease((t - 6) / 1.2);
      c.drawImage(parts.plate, 0, 0);
      c.globalAlpha = 1;
    }
    pic(3, ease((t - 9.9) / 1.7));

    if (t > 9 && t < 11.6) {
      const q = ease((t - 9) / 1.9);
      c.save();
      c.beginPath();
      c.moveTo(754, 335);
      c.arc(754, 335, 520, -1.9, -1.9 + q * Math.PI * 2);
      c.clip();
      c.globalAlpha = cl((t - 9) / 0.8);
      c.drawImage(parts.logo.o, parts.logo.x, parts.logo.y);
      c.restore();
      orbit(t, Math.sin(Math.PI * cl((t - 9) / 2.6)), 360 + 220 * (1 - q), 105 + 90 * (1 - q), 5);
    }

    if (t > 6) {
      const m = ease((t - 9) / 2);
      const born = ease((t - 6) / 2);
      drawGlobe(
        808 - 54 * m,
        259 + 72 * m + (1 - born) * 55 + Math.sin(t * 0.9) * 5 * (1 - m),
        (232 - 142 * m) * (0.7 + 0.3 * born),
        t,
        born
      );
    }

    orbit(t, ease((t - 7) / 1.5) * (1 - ease((t - 9) / 0.6)), 310, 85, 1.6);
    orbit(t, ease((t - 11) / 1), 360, 105, 1.3);

    const flash = Math.sin(Math.PI * cl((t - 10.7) / 1.3));
    if (flash > 0) glow(754, 335, 430, 330, '200,255,200', 0.32 * flash);

    // Volumetric sunlight rays
    c.save();
    c.globalCompositeOperation = 'screen';
    for (let i = 0; i < 4; i++) {
      const x = W * (0.4 + i * 0.07) + Math.sin(t * 0.3 + i * 2) * 25;
      c.fillStyle = 'rgba(190,255,170,' + (0.025 + 0.015 * Math.sin(t * 0.7 + i)) * cl(t / 3) + ')';
      c.beginPath();
      c.moveTo(W * 0.5 + i * 12, 0);
      c.lineTo(x - W * 0.28, H * 0.7);
      c.lineTo(x - W * 0.22, H * 0.7);
      c.fill();
    }
    c.restore();

    // Soft mist wisps
    for (let i = 0; i < 7; i++) {
      glow((rnd(i) * W + t * (9 + i * 2)) % (W + 600) - 300, H * (0.6 + rnd(i + 9) * 0.09), 270, 55, '190,230,210', 0.11 * cl(t / 3));
    }

    // Flowing water reflection distortion sampled cleanly
    snap();
    c.save();
    c.setTransform(1, 0, 0, 1, 0, 0);
    for (let y = Math.round(H * 0.77); y < H; y += 3) {
      const d = cl((y - H * 0.77) / (H * 0.2));
      c.drawImage(
        state.buf,
        0, y, W, 3,
        (Math.sin(y * 0.085 - t * 2.1) * 4 + Math.sin(y * 0.031 + t * 1.3) * 2) * d, y, W, 3
      );
    }
    c.restore();

    if (t > 3) {
      c.lineWidth = 2;
      for (let i = 0; i < 4; i++) {
        const q = ((t - 3) * 0.28 + i / 4) % 1;
        c.strokeStyle = 'rgba(200,255,230,' + 0.35 * (1 - q) * cl(t - 3) + ')';
        c.beginPath();
        c.ellipse(W / 2, H * 0.755, W * (0.2 + q * 0.2), H * (0.02 + q * 0.06), 0, 0, 7);
        c.stroke();
      }
    }

    // Splash droplets under gravity
    for (let i = 0; i < 260; i++) {
      const a = t - 3.2 - rnd(i) * 1.4;
      const life = 0.7 + rnd(i + 1);
      if (a < 0 || a > life) continue;
      const vx = (rnd(i + 2) - 0.5) * 260;
      const vy = 180 + rnd(i + 3) * 330;
      const x = W / 2 + (rnd(i + 4) - 0.5) * W * 0.34 + vx * a;
      const y = H * 0.74 - vy * a + 0.5 * (2 * vy / life) * a * a;
      c.strokeStyle = 'rgba(225,255,245,' + 0.8 * (1 - a / life) + ')';
      c.lineWidth = 1 + rnd(i + 5) * 2.5;
      c.lineCap = 'round';
      c.beginPath();
      c.moveTo(x, y);
      c.lineTo(x - vx * 0.025, y + (vy - 2 * vy / life * a) * 0.025);
      c.stroke();
    }

    // Four holographic panels sliding in sequentially (12–16s)
    parts.panels.forEach((p, n) => {
      const a = t - 12 - n;
      if (a <= 0) return;
      const u = out(a / 0.95);
      const d = n < 2 ? -1 : 1;
      const w = p.o.width;
      const h = p.o.height;
      c.save();
      c.globalAlpha = cl(a / 0.6);
      c.translate(p.x + w / 2 + d * (1 - u) * 130, p.y + h / 2 + Math.sin(t * 1.1 + n * 1.7) * 4 * u);
      c.transform(0.8 + 0.2 * u, d * (1 - u) * 0.12, 0, 1, 0, 0);
      c.drawImage(p.o, -w / 2, -h / 2);
      detail(n, w, h, t);
      c.restore();
    });

    // Scene 5: Brand reveal (16–18s)
    if (t > 16) {
      const u = ease((t - 16) / 1.6);
      const b = parts.brand;
      c.save();
      c.beginPath();
      c.rect(b.x, 0, b.o.width * u, H);
      c.clip();
      c.globalAlpha = cl((t - 16) / 0.8);
      c.drawImage(b.o, b.x, b.y + (1 - u) * 18);
      c.restore();
    }

    // Floating leaves & light motes
    for (let i = 0; i < 45; i++) {
      const x = (rnd(i + 40) * W + Math.sin(t * 0.6 + i) * 30 + t * 6) % W;
      const y = ((rnd(i + 80) * H + t * (i % 5 ? -7 : 28)) % H + H) % H;
      c.save();
      c.translate(x, y);
      c.rotate(Math.sin(t * 0.8 + i) * 1.2);
      c.globalAlpha = cl(t / 3) * (i % 5 ? 0.25 + 0.25 * Math.sin(t * 1.5 + i) : 0.7);
      c.fillStyle = i % 5 ? '#dcffc0' : '#4f9a3c';
      c.beginPath();
      c.ellipse(0, 0, i % 5 ? 2 : 9 + rnd(i) * 7, i % 5 ? 2 : 4, 0, 0, 7);
      c.fill();
      c.restore();
    }

    // Leaf-tipped progress bar & GreenMind motto (18–22s)
    const l = ease((t - 18) / 0.8);
    if (l) {
      const x = W * 0.27;
      const y = H * 0.855;
      const w = W * 0.46;
      const q = ease((t - 18.4) / 3.4);
      c.globalAlpha = l;
      c.fillStyle = '#021a10cc';
      c.beginPath();
      if (typeof c.roundRect === 'function') {
        c.roundRect(x - 35, y - 26, w + 80, 88, 20);
      } else {
        c.rect(x - 35, y - 26, w + 80, 88);
      }
      c.fill();
      c.fillStyle = '#ffffff2a';
      c.fillRect(x, y - 5, w, 9);
      c.shadowColor = c.fillStyle = '#63e86a';
      c.shadowBlur = 14;
      c.fillRect(x, y - 5, w * q, 9);
      c.beginPath();
      c.ellipse(x + w * q + 12, y - 8, 18, 9, -0.6, 0, 7);
      c.fill();
      c.shadowBlur = 0;
      for (let i = 0; i < 9; i++) {
        const f = (t * 0.45 + i / 9) % 1;
        glow(x + f * w * q, y, 34, 10, '235,255,220', 0.75);
      }
      for (let i = 0; i < 36; i++) {
        const f = (t * 0.3 + rnd(i)) % 1;
        glow(x + rnd(i + 3) * w * q, y - f * 55, 4, 4, '170,255,150', 1 - f);
      }
      c.fillStyle = '#fff';
      c.font = '600 22px "Segoe UI", system-ui, sans-serif';
      c.textAlign = 'center';
      c.fillText('LET\u2019S BUILD A GREENER PLANET TOGETHER.', W / 2, y + 42);
      c.globalAlpha = 1;
    }

    c.restore();

    // Radial zoom motion blur into website reveal (22–24s)
    const k = ease((t - 22) / 2);
    if (k) {
      snap();
      for (let i = 1; i <= 7; i++) {
        const s = 1 + k * i * 0.07;
        c.globalAlpha = 0.34;
        c.drawImage(state.buf, W / 2 - W * s / 2, H * 0.45 - H * 0.45 * s, W * s, H * s);
      }
      c.globalAlpha = 1;
      glow(W / 2, H * 0.45, W * 0.8, H * 0.8, '110,230,130', 0.55 * k);
    }
  }

  function renderFrame(t) {
    const c = state.ctx;
    if (!c || !state.splashEl) return;

    const isAwake = t >= 1.15;
    state.splashEl.classList.toggle('intro-ready', isAwake);
    state.splashEl.classList.toggle('cinema-framed', isAwake);

    if (t < 3) {
      c.setTransform(1, 0, 0, 1, 0, 0);
      c.clearRect(0, 0, W, H);
      if (t < 1.15) {
        // Scene 1: Deliberate empty #000 black frame
        c.fillStyle = '#000';
        c.fillRect(0, 0, W, H);
      } else {
        // Scene 2: Full-screen anime-inspired emerald awakening bloom
        const p = cl((t - 1.15) / 1.85);
        const g = c.createRadialGradient(W * 0.5, H * 0.48, 0, W * 0.5, H * 0.48, W * 0.78);
        g.addColorStop(0, '#baff9a');
        g.addColorStop(0.2, '#55ed68');
        g.addColorStop(0.58, '#0e9c42');
        g.addColorStop(1, '#022d18');
        c.fillStyle = g;
        c.fillRect(0, 0, W, H);

        c.save();
        c.globalCompositeOperation = 'screen';
        const pulse = 0.5 + 0.5 * Math.sin(t * 5.2);
        const halo = c.createRadialGradient(W * 0.5, H * 0.48, 20, W * 0.5, H * 0.48, W * (0.2 + 0.12 * pulse));
        halo.addColorStop(0, 'rgba(230,255,205,' + 0.22 * p + ')');
        halo.addColorStop(1, 'rgba(130,255,130,0)');
        c.fillStyle = halo;
        c.fillRect(0, 0, W, H);

        for (let i = 0; i < 34; i++) {
          const a = rnd(i) * Math.PI * 2 + t * (0.35 + rnd(i + 4) * 0.2);
          const r = W * (0.08 + ((rnd(i + 9) + t * 0.12) % 1) * 0.58);
          const x = W * 0.5 + Math.cos(a) * r;
          const y = H * 0.48 + Math.sin(a) * r * 0.68;
          c.strokeStyle = 'rgba(218,255,200,' + (0.08 + 0.24 * p) + ')';
          c.lineWidth = 1 + rnd(i + 2) * 2;
          c.beginPath();
          c.moveTo(x, y);
          c.lineTo(x - Math.cos(a) * 30, y - Math.sin(a) * 30);
          c.stroke();
        }
        c.restore();

        // Crossfade into forest cinematography underneath in final 0.65s
        if (t > 2.35) {
          renderScene(0);
          c.save();
          c.globalAlpha = 1 - cl((t - 2.35) / 0.65);
          c.fillStyle = g;
          c.fillRect(0, 0, W, H);
          c.restore();
        }
      }
      return;
    }

    renderScene(t - 3);
  }

  function tick(now) {
    if (state.done || !state.active) return;
    if (state.start === undefined) state.start = now;
    const t = (now - state.start) / 1000;
    if (t < TOTAL_SEC) {
      renderFrame(t);
      state.raf = requestAnimationFrame(tick);
    } else {
      renderFrame(TOTAL_SEC);
      completeIntro(false);
    }
  }

  function disposeResources() {
    state.active = false;
    if (state.raf !== null) {
      cancelAnimationFrame(state.raf);
      state.raf = null;
    }
    if (state.captionTimer) {
      clearTimeout(state.captionTimer);
      state.captionTimer = null;
    }
    if (state.exitTimer) {
      clearTimeout(state.exitTimer);
      state.exitTimer = null;
    }
    if (state.glEarth) {
      state.glEarth.dispose();
      state.glEarth = null;
    }
    if (state.buf) {
      state.buf.width = 0;
      state.buf.height = 0;
      state.buf = null;
      state.bctx = null;
    }
    if (state.gc) {
      state.gc.width = 0;
      state.gc.height = 0;
      state.gc = null;
      state.gx = null;
    }
    if (state.parts) {
      ['logo', 'isle', 'brand'].forEach((k) => {
        if (state.parts[k] && state.parts[k].o) {
          state.parts[k].o.width = 0;
          state.parts[k].o.height = 0;
        }
      });
      if (Array.isArray(state.parts.panels)) {
        state.parts.panels.forEach((p) => {
          if (p && p.o) {
            p.o.width = 0;
            p.o.height = 0;
          }
        });
      }
      if (state.parts.plate) {
        state.parts.plate.width = 0;
        state.parts.plate.height = 0;
      }
      state.parts = null;
    }
    state.outImageData = null;
    state.sphereMap = null;
    state.tex = null;
    state.images = null;
    if (state.cvEl) {
      state.cvEl.width = 0;
      state.cvEl.height = 0;
    }
    if (state.splashEl) {
      state.splashEl.classList.remove('intro-ready', 'cinema-framed', 'gm-intro-exiting');
      state.splashEl.style.display = 'none';
      state.splashEl.setAttribute('aria-hidden', 'true');
    }
    document.body.classList.remove('gm-splash-lock');
  }

  function completeIntro(isImmediateSkip) {
    if (state.done) return;
    state.done = true;
    state.active = false;
    if (state.raf !== null) {
      cancelAnimationFrame(state.raf);
      state.raf = null;
    }
    if (state.captionTimer) {
      clearTimeout(state.captionTimer);
      state.captionTimer = null;
    }
    if (state.captionEl) state.captionEl.classList.remove('visible');

    const cb = state.onDone;
    state.onDone = null;
    const initPromise = state.initPromise || Promise.resolve();
    state.initPromise = null;

    Promise.resolve(initPromise).then(() => {
      if (typeof cb === 'function') cb();
      if (state.splashEl) {
        state.splashEl.classList.add('gm-intro-exiting');
      }
      const fadeMs = isImmediateSkip ? 320 : 1150;
      state.exitTimer = setTimeout(() => {
        disposeResources();
        if (typeof global.__startDeferredModels === 'function') {
          global.__startDeferredModels();
        }
        try {
          global.dispatchEvent(new Event('greenmind:done'));
        } catch (e) {}
      }, fadeMs);
    });
  }

  function prepareAssets() {
    if (state.preloadPromise) return state.preloadPromise;
    state.preloadPromise = Promise.all(
      ASSETS.map((src) => {
        const img = new Image();
        img.decoding = 'async';
        img.src = src;
        if (typeof img.decode === 'function') {
          return img.decode().catch(() => img).then(() => img);
        }
        return new Promise((resolve) => {
          img.onload = () => resolve(img);
          img.onerror = () => resolve(img);
        });
      })
    ).then((imgs) => {
      if (state.done) return imgs;
      state.images = imgs;
      if (!state.buf) {
        state.buf = document.createElement('canvas');
        state.buf.width = W;
        state.buf.height = H;
        state.bctx = state.buf.getContext('2d');
      }

      // Extract Earth disk pixel buffer for 2D fallback renderer
      if (imgs[2] && imgs[2].naturalWidth > 0) {
        const oc = document.createElement('canvas');
        oc.width = oc.height = 450;
        const og = oc.getContext('2d');
        og.drawImage(imgs[2], 583, 34, 450, 450, 0, 0, 450, 450);
        state.tex = og.getImageData(0, 0, 450, 450).data;
        oc.width = oc.height = 0;

        const plate = document.createElement('canvas');
        plate.width = W;
        plate.height = H;
        const pg = plate.getContext('2d');
        pg.drawImage(imgs[2], 0, 0);
        const hole = document.createElement('canvas');
        hole.width = W;
        hole.height = H;
        const hg = hole.getContext('2d');
        hg.drawImage(imgs[0], 0, 0);
        hg.globalCompositeOperation = 'destination-in';
        const rg = hg.createRadialGradient(808, 259, 240, 808, 259, 330);
        rg.addColorStop(0, '#000');
        rg.addColorStop(1, '#0000');
        hg.fillStyle = rg;
        hg.fillRect(0, 0, W, H);
        pg.drawImage(hole, 0, 0);
        hole.width = hole.height = 0;

        state.parts = {
          plate: plate,
          logo: cutRegion(imgs[3], 0.25, 0.01, 0.52, 0.56, 0.12),
          isle: cutRegion(imgs[1], 0.2, 0.45, 0.6, 0.35, 0.2),
          brand: cutRegion(imgs[5], 0.2, 0.5, 0.6, 0.35, 0.12),
          panels: [[0.02, 0.06, 0.28, 0.28], [0.02, 0.35, 0.28, 0.31], [0.7, 0.04, 0.29, 0.3], [0.7, 0.35, 0.29, 0.31]].map(
            (r) => cutRegion(imgs[4], r[0], r[1], r[2], r[3], 0.08)
          )
        };

        // Try WebGL Three.js 3D Earth; falls back silently to 2D raycast globe if unavailable
        state.glEarth = createThreeEarthCompositor(imgs[2]);
      }
      return imgs;
    });
    return state.preloadPromise;
  }

  function start(options) {
    const opts = options || {};
    if (state.raf !== null) {
      cancelAnimationFrame(state.raf);
      state.raf = null;
    }
    if (state.captionTimer) {
      clearTimeout(state.captionTimer);
      state.captionTimer = null;
    }
    if (state.exitTimer) {
      clearTimeout(state.exitTimer);
      state.exitTimer = null;
    }
    if (state.glEarth) {
      state.glEarth.dispose();
      state.glEarth = null;
    }

    const splashEl = document.getElementById('gmStartupSplash');
    if (!splashEl) {
      if (typeof opts.onComplete === 'function') opts.onComplete();
      return;
    }

    const cvEl = splashEl.querySelector('#gmIntroCanvas') || splashEl.querySelector('canvas');
    if (!cvEl) {
      if (typeof opts.onComplete === 'function') opts.onComplete();
      return;
    }

    cvEl.width = W;
    cvEl.height = H;
    state.splashEl = splashEl;
    state.cvEl = cvEl;
    state.ctx = cvEl.getContext('2d');
    state.captionEl = splashEl.querySelector('.cine-caption');
    state.eyebrowEl = state.captionEl ? state.captionEl.querySelector('.cine-eyebrow') : null;
    state.lineEl = state.captionEl ? state.captionEl.querySelector('.cine-line') : null;
    state.onDone = opts.onComplete || null;
    state.initPromise = opts.initPromise || Promise.resolve();
    state.done = false;
    state.active = true;
    state.activeBeat = -1;
    state.start = undefined;

    document.body.classList.add('gm-splash-lock');
    splashEl.classList.remove('intro-ready', 'cinema-framed', 'gm-intro-exiting');
    splashEl.style.display = 'grid';
    splashEl.style.opacity = '1';
    splashEl.removeAttribute('aria-hidden');

    // Draw guaranteed Scene 1 pure-black frame immediately while preloading assets
    renderFrame(0);

    const prefersReduced = global.matchMedia && global.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) {
      Promise.resolve(state.initPromise).then(() => {
        setTimeout(() => completeIntro(true), 250);
      });
      return;
    }

    prepareAssets().then(() => {
      if (state.done || !state.active) return;
      state.start = undefined;
      state.raf = requestAnimationFrame(tick);
    }).catch(() => {
      completeIntro(true);
    });
  }

  function skip() {
    if (state.done) return;
    completeIntro(true);
  }

  global.GreenMindIntro = {
    start: start,
    skip: skip,
    dispose: disposeResources
  };
})(window);
