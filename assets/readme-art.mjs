// Draws the README's banner and pipeline diagram, light and dark.
//   node assets/readme-art.mjs assets
import fs from 'node:fs';
import path from 'node:path';

const OUT = process.argv[2] ?? 'assets';
fs.mkdirSync(OUT, { recursive: true });

const THEMES = {
  light: {
    bg: '#fcfcfd', soft: '#f3f4f6', card: '#f6f7f9', fg: '#1c1d22', fgSoft: '#5a5d6b', faint: '#8a8e9c',
    line: '#e2e3ea', accent: '#1e8e3e', accentSoft: '#e8f5ec',
    wall: '#e9e4da', wall2: '#d9d2c4', shelf: '#b49a7a', plant: '#6f9e6b', coat: '#4a4f5c', skin: '#e0b494',
    shirt: '#f2f2f0', cap: '#2f7a4f', card2: '#f2c94c',
  },
  dark: {
    bg: '#121318', soft: '#1a1c22', card: '#1a1c22', fg: '#e6e7ec', fgSoft: '#a9adbd', faint: '#7a7f91',
    line: '#2a2d37', accent: '#5cc98d', accentSoft: '#152a1f',
    wall: '#3a3732', wall2: '#2e2b27', shelf: '#6b5a46', plant: '#4c7348', coat: '#20232b', skin: '#c99c7c',
    shirt: '#d9d9d6', cap: '#2a6b45', card2: '#e0b53c',
  },
};

const SANS = "ui-sans-serif, -apple-system, 'Segoe UI', Inter, Roboto, Helvetica, Arial, sans-serif";
const MONO = "ui-monospace, 'SF Mono', 'Cascadia Code', Menlo, Consolas, 'Liberation Mono', monospace";
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function banner(t) {
  // A video-call frame: blurred room, sharp person, sharp card held up, with a focus bracket.
  const fx = 700, fy = 46, fw = 520, fh = 292;
  const corner = (x, y, dx, dy) => `<path d="M${x} ${y + dy * 18} V${y} H${x + dx * 18}" stroke="${t.accent}" stroke-width="4" fill="none" stroke-linecap="round"/>`;
  const bx1 = 1052, by1 = 104, bx2 = 1150, by2 = 236;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="380" viewBox="0 0 1280 380" role="img" aria-label="SmartBlur: background blur that keeps what you're showing sharp. Illustration of a video call where the room is blurred but the person and the card they hold up are sharp.">
  <defs>
    <pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1.2" fill="${t.line}"/>
    </pattern>
    <linearGradient id="fade" x1="0" x2="1" y1="0" y2="0">
      <stop offset="0" stop-color="${t.bg}" stop-opacity="1"/>
      <stop offset="0.55" stop-color="${t.bg}" stop-opacity="0.2"/>
      <stop offset="1" stop-color="${t.bg}" stop-opacity="0"/>
    </linearGradient>
    <filter id="blur" x="-10%" y="-10%" width="120%" height="120%"><feGaussianBlur stdDeviation="7"/></filter>
    <clipPath id="frame"><rect x="${fx}" y="${fy}" width="${fw}" height="${fh}" rx="14"/></clipPath>
  </defs>
  <rect width="1280" height="380" rx="18" fill="${t.bg}"/>
  <rect width="1280" height="380" rx="18" fill="url(#dots)"/>
  <rect width="1280" height="380" rx="18" fill="url(#fade)"/>
  <rect x="0.5" y="0.5" width="1279" height="379" rx="18" fill="none" stroke="${t.line}"/>

  <text x="72" y="166" font-family="${SANS}" font-size="100" font-weight="700" letter-spacing="-4" fill="${t.fg}">Smart<tspan fill="${t.accent}">Blur</tspan></text>
  <text x="76" y="236" font-family="${SANS}" font-size="31" font-weight="600" letter-spacing="-0.5" fill="${t.fg}">Background blur that knows what you mean</text>
  <text x="76" y="280" font-family="${SANS}" font-size="19" fill="${t.fgSoft}">Hold something up or point at it on a video call,</text>
  <text x="76" y="308" font-family="${SANS}" font-size="19" fill="${t.fgSoft}">and it stays sharp. Everything else blurs.</text>

  <g clip-path="url(#frame)">
    <rect x="${fx}" y="${fy}" width="${fw}" height="${fh}" fill="${t.wall}"/>
    <g filter="url(#blur)">
      <rect x="${fx}" y="${fy + 200}" width="${fw}" height="${fh - 200}" fill="${t.wall2}"/>
      <rect x="${fx + 30}" y="${fy + 60}" width="150" height="12" fill="${t.shelf}"/>
      <rect x="${fx + 30}" y="${fy + 130}" width="150" height="12" fill="${t.shelf}"/>
      <rect x="${fx + 44}" y="${fy + 28}" width="18" height="32" fill="${t.plant}"/>
      <rect x="${fx + 70}" y="${fy + 36}" width="24" height="24" fill="${t.card2}"/>
      <rect x="${fx + 110}" y="${fy + 98}" width="40" height="32" fill="${t.coat}"/>
      <circle cx="${fx + 60}" cy="${fy + 100}" r="20" fill="${t.plant}"/>
      <path d="M${fx + 420} ${fy + 40} l30 0 l18 150 l-66 0 Z" fill="${t.coat}"/>
      <path d="M${fx + 470} ${fy + 50} l26 0 l16 140 l-58 0 Z" fill="${t.coat}" opacity="0.8"/>
    </g>
    <path d="M${fx + 150} ${fy + fh} C${fx + 160} ${fy + 225}, ${fx + 200} ${fy + 205}, ${fx + 260} ${fy + 200} C${fx + 320} ${fy + 205}, ${fx + 360} ${fy + 225}, ${fx + 370} ${fy + fh} Z" fill="${t.shirt}"/>
    <rect x="${fx + 240}" y="${fy + 160}" width="40" height="46" rx="10" fill="${t.skin}"/>
    <ellipse cx="${fx + 260}" cy="${fy + 130}" rx="46" ry="54" fill="${t.skin}"/>
    <path d="M${fx + 212} ${fy + 112} C${fx + 214} ${fy + 66}, ${fx + 306} ${fy + 66}, ${fx + 308} ${fy + 112} Z" fill="${t.cap}"/>
    <path d="M${fx + 290} ${fy + 108} q30 0 44 10 l-44 2 Z" fill="${t.cap}"/>
    <rect x="${bx1 + 14}" y="${by1 + 14}" width="70" height="96" rx="6" fill="${t.card2}" transform="rotate(-6 ${bx1 + 49} ${by1 + 62})"/>
    <rect x="${bx1 + 26}" y="${by1 + 30}" width="44" height="8" rx="3" fill="${t.fg}" opacity="0.55" transform="rotate(-6 ${bx1 + 49} ${by1 + 62})"/>
    <rect x="${bx1 + 26}" y="${by1 + 46}" width="34" height="6" rx="3" fill="${t.fg}" opacity="0.35" transform="rotate(-6 ${bx1 + 49} ${by1 + 62})"/>
    <rect x="${bx1 + 4}" y="${by1 + 86}" width="56" height="34" rx="14" fill="${t.skin}"/>
    <rect x="${bx1 + 16}" y="${by1 + 112}" width="40" height="${fy + fh - by1 - 112}" rx="12" fill="${t.skin}"/>
  </g>
  <rect x="${fx + 0.5}" y="${fy + 0.5}" width="${fw - 1}" height="${fh - 1}" rx="14" fill="none" stroke="${t.line}"/>
  ${corner(bx1, by1, 1, 1)}${corner(bx2, by1, -1, 1)}${corner(bx1, by2, 1, -1)}${corner(bx2, by2, -1, -1)}
  <rect x="${fx + 16}" y="${fy + fh - 46}" width="214" height="32" rx="16" fill="${t.bg}" opacity="0.92"/>
  <circle cx="${fx + 36}" cy="${fy + fh - 30}" r="6" fill="${t.accent}"/>
  <text x="${fx + 50}" y="${fy + fh - 24}" font-family="${SANS}" font-size="16" font-weight="600" fill="${t.fg}">holding something up</text>
</svg>
`;
}

function diagram(t) {
  const W = 1280, H = 540;
  const box = (x, y, w, h, title, sub, { rf = false, size = 19 } = {}) => `
  <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="${rf ? t.accentSoft : t.card}" stroke="${rf ? t.accent : t.line}" stroke-width="${rf ? 1.6 : 1}"/>
  <text x="${x + 18}" y="${y + 31}" font-family="${SANS}" font-size="${size}" font-weight="650" fill="${t.fg}">${esc(title)}</text>
  ${sub.map((s, i) => `<text x="${x + 18}" y="${y + 55 + i * 21}" font-family="${SANS}" font-size="15" fill="${t.fgSoft}">${s}</text>`).join('\n  ')}`;
  const arrow = (x1, y1, x2, y2, color = t.faint) => {
    const a = Math.atan2(y2 - y1, x2 - x1), L = 9;
    const p = (s) => `${x2 - L * Math.cos(a + s)},${y2 - L * Math.sin(a + s)}`;
    return `<path d="M${x1} ${y1} L${x2} ${y2}" stroke="${color}" stroke-width="1.8" fill="none"/>
  <path d="M${x2} ${y2} L${p(0.45)} L${p(-0.45)} Z" fill="${color}"/>`;
  };
  const code = (s) => `<tspan font-family="${MONO}" font-size="14" fill="${t.accent}">${s}</tspan>`;

  // column 1: camera; column 2: models; column 3: decisions; column 4: output
  const cam = { x: 32, y: 214, w: 170, h: 92 };
  const mx = 250, mw = 330, mh = 92, my = [40, 152, 264, 376];
  const models = [
    ['Hands', ['MediaPipe, 21 landmarks per hand', 'every frame']],
    ['Writing', ['DocTR text detector (OpenVINO)', 'only while you point']],
    ['Objects and people', [`RF-DETR-Seg via ${code('inference')}`, `${code('trackers')} ByteTrack, ${code('supervision')}`], true],
    ['Person matte', ['MediaPipe selfie segmenter', 'every frame']],
  ];
  const dx = 640, dw = 300;
  const intentB = { x: dx, y: 70, h: 150 };
  const gateB = { x: dx, y: 300, h: 150 };
  const ox = 1000, ow = 248;
  const focusB = { x: ox, y: 70, h: 120 };
  const outB = { x: ox, y: 300, h: 150 };

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="SmartBlur pipeline. Each webcam frame goes to four models: MediaPipe person matte, MediaPipe hands, Roboflow RF-DETR-Seg with ByteTrack in a background thread, and a DocTR text detector while pointing. Intent rules pick a held or pointed-at target, a focus state machine locks and releases it, and the matte (the person, gated to RF-DETR's mask of the user, plus the focused object) drives the blur sent to the OBS Virtual Camera.">
  <rect width="${W}" height="${H}" rx="18" fill="${t.bg}"/>
  <rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="18" fill="none" stroke="${t.line}"/>
  ${box(cam.x, cam.y, cam.w, cam.h, 'Webcam', ['1280×720, 30 fps', 'models at 640×360'])}
  ${models.map(([title, sub, rf], i) => `${arrow(cam.x + cam.w, cam.y + cam.h / 2, mx - 4, my[i] + mh / 2)}
  ${box(mx, my[i], mw, mh, title, sub, { rf })}`).join('\n  ')}

  ${arrow(mx + mw, my[0] + mh / 2, dx - 4, intentB.y + 50)}
  ${arrow(mx + mw, my[1] + mh / 2, dx - 4, intentB.y + 90)}
  ${arrow(mx + mw, my[2] + mh / 2 - 10, dx - 4, intentB.y + 130)}
  ${box(intentB.x, intentB.y, dw, intentB.h, 'Intent', ['Held: hand on the object, or touching', 'you at the frame edge while moving', 'Pointing: finger ray, 18° cone,', 'nearest object or writing'])}

  ${arrow(mx + mw, my[2] + mh / 2 + 10, dx - 4, gateB.y + 50)}
  ${arrow(mx + mw, my[3] + mh / 2, dx - 4, gateB.y + 110)}
  ${box(gateB.x, gateB.y, dw, gateB.h, 'Matte', ['person matte × user gate', '(RF-DETR’s mask of you + your hands,', 'so jackets and chairs still blur)', '∪ the focused object’s mask'])}

  ${arrow(dx + dw, intentB.y + 60, ox - 4, focusB.y + 60)}
  ${box(focusB.x, focusB.y, ow, focusB.h, 'Focus', ['locks after 3 frames,', 'releases after ~25,', 'fades over 0.2 s'])}
  ${arrow(ox + 40, focusB.y + focusB.h, dx + dw - 30, gateB.y - 4)}
  <text x="${ox + 10}" y="${(focusB.y + focusB.h + gateB.y) / 2 + 22}" font-family="${SANS}" font-size="14" fill="${t.faint}">focused object</text>
  ${arrow(dx + dw, gateB.y + 75, ox - 4, outB.y + 75)}
  ${box(outB.x, outB.y, ow, outB.h, 'Blur and send', ['blur at ¼ resolution,', 'blend with the matte →', 'OBS Virtual Camera →', 'your video-call app'])}

  <rect x="32" y="${H - 52}" width="18" height="18" rx="4" fill="${t.accentSoft}" stroke="${t.accent}" stroke-width="1.6"/>
  <text x="60" y="${H - 37}" font-family="${SANS}" font-size="15" fill="${t.fgSoft}">Roboflow open source: ${code('inference')} (RF-DETR-Seg), ${code('supervision')}, ${code('trackers')}. Detection runs in its own thread at up to 12 Hz; the main loop never waits for it.</text>
</svg>
`;
}

for (const [name, t] of Object.entries(THEMES)) {
  fs.writeFileSync(path.join(OUT, `banner-${name}.svg`), banner(t));
  fs.writeFileSync(path.join(OUT, `pipeline-${name}.svg`), diagram(t));
}
console.log('wrote', fs.readdirSync(OUT).filter((f) => f.endsWith('.svg')).join(', '));
