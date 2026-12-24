/**
 * AstroPareidolia-Bench — 1-Click Automated 60-Item Google Form Builder
 * Creates a 100% self-contained, anonymous 60-item forced-choice Google Form
 * with embedded side-by-side Option A vs. Option B night-sky star charts and
 * a linked Google Sheet for responses (zsh free hosting).
 *
 * HOW TO RUN:
 *   1. Open https://script.google.com -> New project
 *   2. Paste this entire file into Code.gs and click Save
 *   3. Select createAstroPareidoliaGoogleForm and click Run
 *   4. Copy the Shareable Form URL printed in the Execution Log!
 */

const SURVEY_DATA = {"p":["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"],"q":[["AP_SURVEY_01",29,"Fish",[[0,2],[0,8],[2,6],[6,8]],"Dragon",[[0,5],[0,8],[1,3],[1,9],[3,9],[3,13],[5,8],[8,10],[10,13]]],["AP_SURVEY_02",29,"Dragon",[[0,5],[0,8],[1,3],[1,9],[3,9],[3,13],[5,8],[8,10],[10,13]],"Crown",[[15,36],[20,21],[20,34],[21,23],[23,46],[34,41],[36,69],[41,83],[46,84],[66,69],[66,84]]],["AP_SURVEY_03",27,"Diamond",[[1,2],[1,6],[2,10],[6,10]],"Bird",[[0,4],[0,7],[1,2],[1,6],[1,7],[1,10],[2,7],[4,7],[6,10]]],["AP_SURVEY_04",9,"Tent",[[0,4],[0,6],[0,25],[6,21]],"Parrot",[[0,4],[0,6],[1,3],[1,5],[5,7]]],["AP_SURVEY_05",9,"Fish",[[0,4],[0,6],[1,3],[1,5],[2,4],[3,6],[5,7],[6,7]],"Tent",[[0,4],[0,6],[0,25],[6,21]]],["AP_SURVEY_06",8,"Hexagon",[[0,4],[0,12],[1,9],[1,12],[2,4]],"Star",[[2,4],[2,5],[2,10],[4,5],[4,10]]],["AP_SURVEY_07",22,"Chair",[[4,8],[6,9],[8,10],[9,10]],"Lion",[[2,5],[2,7],[3,5],[3,19],[5,22],[6,7],[13,28],[13,41],[22,41],[25,28]]],["AP_SURVEY_08",22,"Chair",[[4,8],[6,9],[8,10],[9,10]],"Castle",[[1,4],[4,8],[6,10],[8,10]]],["AP_SURVEY_09",32,"Crown",[[0,8],[0,12],[0,22],[7,12],[8,12]],"Fish",[[22,36],[24,36],[31,36],[34,36]]],["AP_SURVEY_10",32,"Crown",[[0,8],[0,12],[0,22],[7,12],[8,12]],"Sailboat",[[0,12],[7,12],[7,13],[13,14]]],["AP_SURVEY_11",20,"Tent",[[1,5],[1,15],[1,18],[1,25]],"Axe",[[9,12],[9,16],[12,20],[12,24],[20,24]]],["AP_SURVEY_12",20,"Bird",[[0,2],[0,27],[0,38],[0,69],[0,81],[2,3],[3,27],[11,38]],"Tent",[[1,5],[1,15],[1,18],[1,25]]],["AP_SURVEY_13",14,"Tent",[[1,2],[2,3],[2,14],[3,7],[3,14]],"Mountain",[[2,3],[3,10],[7,10],[7,17]]],["AP_SURVEY_14",11,"Flamingo",[[0,1],[1,2],[1,3],[1,5],[1,6],[1,7],[1,14],[2,13],[6,12],[14,20]],"Triangle",[[0,1],[0,4],[1,6],[4,6]]],["AP_SURVEY_15",11,"Bird",[[0,1],[0,4],[0,9],[1,2],[1,3],[1,5],[3,7],[4,7]],"Triangle",[[0,1],[0,4],[1,6],[4,6]]],["AP_SURVEY_16",13,"Fish",[[0,1],[0,6],[1,4],[1,5],[1,37],[4,6]],"Mountain",[[1,2],[1,8],[3,4],[4,8]]],["AP_SURVEY_17",13,"Spoon",[[1,8],[1,9],[2,9],[4,8],[4,12]],"Mountain",[[1,2],[1,8],[3,4],[4,8]]],["AP_SURVEY_18",34,"Fish",[[1,3],[1,12],[3,10],[3,11],[10,12]],"Snake",[[0,5],[0,17],[1,9],[1,12],[1,15],[2,13],[2,20],[5,13],[9,12],[15,17]]],["AP_SURVEY_19",34,"Scorpion",[[0,5],[0,8],[2,13],[2,20],[4,14],[5,13],[14,49],[20,49]],"Snake",[[0,5],[0,17],[1,9],[1,12],[1,15],[2,13],[2,20],[5,13],[9,12],[15,17]]],["AP_SURVEY_20",18,"Camel",[[0,18],[1,3],[3,6],[6,11],[9,11],[9,14],[12,18],[12,25],[14,25]],"Horse",[[1,3],[1,6],[3,17],[5,15],[6,11],[9,11],[9,14],[11,15]]],["AP_SURVEY_21",18,"Camel",[[0,18],[1,3],[3,6],[6,11],[9,11],[9,14],[12,18],[12,25],[14,25]],"Castle",[[1,3],[1,6],[1,26],[3,29],[6,11],[20,26]]],["AP_SURVEY_22",31,"Lightning",[[0,2],[0,10],[4,8],[8,10]],"Flamingo",[[1,5],[1,7],[1,14],[1,16],[1,20],[5,33],[12,14],[12,33]]],["AP_SURVEY_23",31,"Lightning",[[0,2],[0,10],[4,8],[8,10]],"Bird",[[3,25],[18,24],[18,50],[22,50]]],["AP_SURVEY_24",3,"Sea Turtle",[[3,5],[3,12],[5,7],[7,12],[7,16],[16,34]],"Horse",[[0,1],[0,3],[0,5],[0,11],[1,4],[1,6],[3,5]]],["AP_SURVEY_25",10,"Dog",[[4,6],[4,7],[6,8],[7,23],[8,9]],"Dragon",[[0,5],[0,10],[0,11],[0,19],[1,8],[1,13],[8,9],[8,13],[9,19]]],["AP_SURVEY_26",4,"Triangle",[[0,5],[0,8],[1,5],[1,8]],"Axe",[[0,1],[0,2],[1,4],[1,5],[4,5]]],["AP_SURVEY_27",4,"Triangle",[[0,5],[0,8],[1,5],[1,8]],"Dolphin",[[0,1],[0,8],[1,4],[2,26],[4,5],[5,39],[8,26],[27,39]]],["AP_SURVEY_28",35,"Lightning",[[1,19],[3,6],[3,16],[6,16],[6,19]],"Scorpion",[[0,4],[0,7],[0,11],[0,13],[1,6],[3,16],[3,21],[5,11],[5,17],[6,16],[17,61],[21,61]]],["AP_SURVEY_29",35,"Parrot",[[0,11],[0,14],[4,7],[4,13],[13,27]],"Lightning",[[1,19],[3,6],[3,16],[6,16],[6,19]]],["AP_SURVEY_30",21,"Umbrella",[[0,1],[0,5],[0,9],[1,10]],"Castle",[[3,26],[3,65],[4,22],[6,26],[7,11],[7,22],[11,65]]],["AP_SURVEY_31",1,"Hexagon",[[1,4],[1,7],[5,7],[5,16]],"Basket",[[9,15],[9,32],[11,15],[11,20],[26,27],[27,32]]],["AP_SURVEY_32",25,"Bird",[[3,14],[3,50],[11,14],[17,28],[17,50]],"Duck",[[0,2],[0,4],[0,11],[4,7],[11,14]]],["AP_SURVEY_33",25,"Spoon",[[0,4],[0,7],[2,4],[2,15]],"Duck",[[0,2],[0,4],[0,11],[4,7],[11,14]]],["AP_SURVEY_34",12,"Mountain",[[4,6],[4,19],[6,9],[8,9]],"Chair",[[0,5],[0,6],[1,4],[2,6],[4,5]]],["AP_SURVEY_35",5,"Cow",[[5,8],[5,11],[6,8],[6,26]],"Train",[[1,4],[1,7],[4,5],[7,22]]],["AP_SURVEY_36",23,"Snake",[[0,16],[0,19],[6,13],[12,16],[12,20],[13,20]],"Axe",[[4,7],[4,10],[7,14],[7,17],[14,17]]],["AP_SURVEY_37",23,"Dolphin",[[4,7],[4,21],[7,14],[10,33],[10,49],[14,17],[17,74],[21,49],[33,50],[50,74]],"Snake",[[0,16],[0,19],[6,13],[12,16],[12,20],[13,20]]],["AP_SURVEY_38",15,"Fan",[[0,1],[1,3],[1,12],[1,14]],"Harp",[[6,21],[6,57],[8,23],[8,87],[21,23],[21,27],[23,39],[24,27]]],["AP_SURVEY_39",15,"Swan",[[0,1],[1,2],[1,3],[1,13],[2,5],[4,13]],"Fan",[[0,1],[1,3],[1,12],[1,14]]],["AP_SURVEY_40",30,"Fish",[[0,13],[4,16],[4,23],[13,21],[15,21],[15,23],[16,35],[35,50],[50,52]],"Windmill",[[1,2],[2,5],[2,8],[2,12]]],["AP_SURVEY_41",30,"Windmill",[[1,2],[2,5],[2,8],[2,12]],"Flamingo",[[1,2],[2,5],[2,8],[2,11],[2,12],[2,14],[2,31],[5,32],[10,11],[10,32],[12,29],[31,53]]],["AP_SURVEY_42",36,"Wheel",[[0,3],[0,7],[1,4],[1,7],[2,3],[4,5],[5,7]],"Bear",[[0,7],[0,12],[2,3],[2,18],[3,12],[5,7],[5,9]]],["AP_SURVEY_43",36,"Sailboat",[[0,3],[0,7],[2,3],[2,5],[5,7]],"Bear",[[0,7],[0,12],[2,3],[2,18],[3,12],[5,7],[5,9]]],["AP_SURVEY_44",16,"Camel",[[7,38],[22,38],[22,50],[50,64],[52,55],[55,67],[64,67]],"Rake",[[4,11],[4,14],[4,17],[11,14]]],["AP_SURVEY_45",6,"Hand",[[0,1],[0,2],[0,4],[0,5],[0,9],[1,7],[2,3],[3,13],[4,7],[6,9]],"Bathtub",[[0,1],[0,10],[2,3],[2,10]]],["AP_SURVEY_46",6,"Whale",[[0,1],[0,9],[1,7],[6,7],[6,9]],"Bathtub",[[0,1],[0,10],[2,3],[2,10]]],["AP_SURVEY_47",33,"Sea Turtle",[[5,12],[6,9],[6,17],[9,12]],"Chair",[[2,3],[2,6],[5,6],[5,12]]],["AP_SURVEY_48",33,"Bird",[[7,8],[8,15],[8,24],[10,22],[15,16],[16,24],[20,22],[20,23],[20,24],[22,23]],"Chair",[[2,3],[2,6],[5,6],[5,12]]],["AP_SURVEY_49",28,"Bear",[[0,6],[0,13],[7,10],[10,13],[13,14]],"Dog",[[5,11],[5,12],[11,13],[12,38],[13,14]]],["AP_SURVEY_50",28,"Sailboat",[[0,3],[1,2],[1,8],[3,9],[8,9]],"Bear",[[0,6],[0,13],[7,10],[10,13],[13,14]]],["AP_SURVEY_51",17,"Scorpion",[[3,8],[3,17],[5,7],[5,12],[7,8],[7,15]],"Bird",[[1,9],[2,4],[2,5],[2,6],[3,4],[3,8],[5,7],[5,11],[6,9],[7,8]]],["AP_SURVEY_52",17,"Scorpion",[[3,8],[3,17],[5,7],[5,12],[7,8],[7,15]],"Palm Tree",[[11,24],[20,44],[24,28],[26,75],[28,44],[38,44],[38,55],[44,52],[44,53],[44,75]]],["AP_SURVEY_53",24,"Dog",[[0,6],[3,4],[3,5],[5,9],[6,9]],"Pliers",[[1,24],[14,40],[17,23],[17,52],[23,40],[24,52]]],["AP_SURVEY_54",24,"Cow",[[1,24],[1,87],[12,17],[12,36],[12,85],[16,21],[16,85],[17,24],[17,37],[25,36],[35,37],[76,87]],"Dog",[[0,6],[3,4],[3,5],[5,9],[6,9]]],["AP_SURVEY_55",19,"Crab",[[7,58],[13,23],[23,57],[55,57],[57,58]],"Camel",[[0,1],[0,11],[1,16],[2,3],[3,4],[4,12],[6,9],[6,11],[6,12]]],["AP_SURVEY_56",19,"Sea Turtle",[[8,14],[8,31],[14,17],[17,31],[17,38]],"Camel",[[0,1],[0,11],[1,16],[2,3],[3,4],[4,12],[6,9],[6,11],[6,12]]],["AP_SURVEY_57",7,"Skull",[[1,3],[1,25],[3,9],[4,9],[4,22],[10,22]],"Broom",[[0,6],[0,8],[0,16],[8,16]]],["AP_SURVEY_58",0,"Train",[[0,2],[0,14],[2,6],[5,7],[7,8],[8,14]],"Boomerang",[[0,2],[0,9],[2,6],[3,13],[3,34],[9,34]]],["AP_SURVEY_59",2,"Palm Tree",[[1,6],[2,15],[2,39],[6,9],[8,28],[9,15],[12,15],[12,20],[15,18],[15,19],[15,28],[15,38]],"Key",[[0,11],[0,13],[1,2],[2,7],[3,5],[3,7],[4,8],[4,13],[5,8],[10,11]]],["AP_SURVEY_60",26,"Crab",[[3,7],[4,13],[7,13],[8,14],[13,14]],"Scorpion",[[0,9],[0,11],[1,6],[1,10],[1,11],[2,9],[2,12],[12,68]]]]};

// Compact 5x7 uppercase bitmap font (each char = 7 rows of 5-bit integers)
const FONT5X7 = {
  ' ': [0,0,0,0,0,0,0],
  ':': [0,4,4,0,4,4,0],
  '-': [0,0,0,14,0,0,0],
  '/': [1,2,2,4,8,8,16],
  '(': [2,4,8,8,8,4,2],
  ')': [8,4,2,2,2,4,8],
  '0': [14,17,19,21,25,17,14],
  '1': [4,12,4,4,4,4,14],
  '2': [14,17,1,6,8,16,31],
  '3': [31,2,4,6,1,17,14],
  '4': [2,6,10,18,31,2,2],
  '5': [31,16,30,1,1,17,14],
  '6': [6,8,16,30,17,17,14],
  '7': [31,1,2,4,8,8,8],
  '8': [14,17,17,14,17,17,14],
  '9': [14,17,17,15,1,2,12],
  'A': [14,17,17,31,17,17,17],
  'B': [30,17,17,30,17,17,30],
  'C': [14,17,16,16,16,17,14],
  'D': [28,18,17,17,17,18,28],
  'E': [31,16,16,30,16,16,31],
  'F': [31,16,16,30,16,16,16],
  'G': [14,17,16,23,17,17,15],
  'H': [17,17,17,31,17,17,17],
  'I': [14,4,4,4,4,4,14],
  'J': [7,2,2,2,2,18,12],
  'K': [17,18,20,24,20,18,17],
  'L': [16,16,16,16,16,16,31],
  'M': [17,27,21,21,17,17,17],
  'N': [17,25,21,19,17,17,17],
  'O': [14,17,17,17,17,17,14],
  'P': [30,17,17,30,16,16,16],
  'Q': [14,17,17,17,21,18,13],
  'R': [30,17,17,30,20,18,17],
  'S': [15,16,16,14,1,1,30],
  'T': [31,4,4,4,4,4,4],
  'U': [17,17,17,17,17,17,14],
  'V': [17,17,17,17,17,10,4],
  'W': [17,17,17,21,21,27,17],
  'X': [17,17,10,4,10,17,17],
  'Y': [17,17,10,4,4,4,4],
  'Z': [31,1,2,4,8,16,31]
};

// 8-color indexed palette: [R, G, B]
const PALETTE = [
  [12, 18, 34],    // 0: outer card bg
  [9, 13, 25],     // 1: sky panel bg
  [56, 80, 138],   // 2: panel border
  [118, 132, 162], // 3: inactive field star
  [45, 115, 150],  // 4: anti-aliased cyan halo
  [105, 220, 255], // 5: bright cyan constellation line & label
  [255, 248, 222], // 6: active constellation star core
  [200, 214, 245]  // 7: header text
];

function createAstroPareidoliaGoogleForm() {
  const form = FormApp.create('Night-Sky Star Pattern Recognition Survey (60 Quick Pairs)');
  form.setDescription(
    [
      'Welcome! In this ~10-12 minute visual perception study, each question shows the EXACT SAME real night-sky star patch twice (Option A on the left, Option B on the right) with two different connected stick-figure constellations.',
      '',
      'For each pair, select which connected star figure more clearly and naturally resembles its stated object or animal concept without unnatural line jumps.',
      '',
      '- No astronomy knowledge is needed: trust your immediate visual impression!',
      '- 100% anonymous (no email or personal data is collected).'
    ].join('\n')
  );
  form.setCollectEmail(false);
  form.setProgressBar(true);
  form.setConfirmationMessage('Thank you! Your 60 visual pattern responses have been recorded.');
  try { form.setRequireLogin(false); } catch (e) {}

  const ss = SpreadsheetApp.create('AstroPareidolia-Bench Human Survey Responses');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());

  const items = SURVEY_DATA.q;
  const patches = SURVEY_DATA.p;

  for (let idx = 0; idx < items.length; idx++) {
    const [itemId, pIdx, labelA, edgesA, labelB, edgesB] = items[idx];
    const qNum = idx + 1;
    const u8 = renderComparisonPNGBytes(qNum, patches[pIdx], labelA, edgesA, labelB, edgesB);
    // Convert Uint8Array to signed Java byte array (-128..127) for Google Apps Script Utilities.newBlob
    const signedBytes = new Array(u8.length);
    for (let b = 0; b < u8.length; b++) signedBytes[b] = u8[b] > 127 ? u8[b] - 256 : u8[b];
    const blob = Utilities.newBlob(signedBytes, 'image/png', itemId + '.png');

    form.addImageItem()
      .setTitle('Pair ' + qNum + ' of 60 — Option A: ' + labelA + '   vs.   Option B: ' + labelB)
      .setImage(blob);

    const mc = form.addMultipleChoiceItem();
    mc.setTitle('Q' + qNum + ' [' + itemId + ']: Which connected star figure more clearly resembles its stated concept?')
      .setChoices([
        mc.createChoice('Option A (' + labelA + ') is more recognizable'),
        mc.createChoice('Equally recognizable (Tie)'),
        mc.createChoice('Option B (' + labelB + ') is more recognizable')
      ])
      .setRequired(true);

    if (qNum % 10 === 0 || qNum === items.length) {
      console.log('Added ' + qNum + '/' + items.length + ' items...');
    }
  }

  const pubUrl = form.getPublishedUrl();
  let shortUrl = pubUrl;
  try { shortUrl = form.shortenFormUrl(pubUrl); } catch (e) {}

  console.log('====================================================');
  console.log('SUCCESS! GOOGLE FORM CREATED WITH ALL 60 IMAGE PAIRS');
  console.log('Shareable Link (send to friends): ' + shortUrl);
  console.log('Full Respondent URL:              ' + pubUrl);
  console.log('Form Editor URL:                  ' + form.getEditUrl());
  console.log('Responses Google Sheet URL:       ' + ss.getUrl());
  console.log('====================================================');
  return { shortUrl: shortUrl, publishedUrl: pubUrl, editUrl: form.getEditUrl(), sheetUrl: ss.getUrl() };
}

function renderComparisonPNGBytes(itemIdx, patchStars, labelA, edgesA, labelB, edgesB) {
  const W = 620, H = 344;
  const pix = new Uint8Array(W * H); // initialized to 0 (card bg)

  function setP(x, y, c) {
    if (x >= 0 && x < W && y >= 0 && y < H) pix[y * W + x] = c;
  }
  function fillRect(x0, y0, w, h, c) {
    for (let y = y0; y < y0 + h; y++) {
      const row = y * W;
      for (let x = x0; x < x0 + w; x++) pix[row + x] = c;
    }
  }
  function strokeRect(x0, y0, w, h, c) {
    for (let x = x0; x < x0 + w; x++) { setP(x, y0, c); setP(x, y0 + h - 1, c); }
    for (let y = y0; y < y0 + h; y++) { setP(x0, y, c); setP(x0 + w - 1, y, c); }
  }
  function fillCircle(cx, cy, r, c) {
    const r2 = r * r;
    const xMin = Math.floor(cx - r), xMax = Math.ceil(cx + r);
    const yMin = Math.floor(cy - r), yMax = Math.ceil(cy + r);
    for (let y = yMin; y <= yMax; y++) {
      for (let x = xMin; x <= xMax; x++) {
        const dx = x - cx, dy = y - cy;
        if (dx * dx + dy * dy <= r2) setP(x, y, c);
      }
    }
  }
  function drawThickLine(x0, y0, x1, y1) {
    const dx = x1 - x0, dy = y1 - y0;
    const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) * 2));
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const px = x0 + dx * t, py = y0 + dy * t;
      fillCircle(px, py, 1.9, 4);
    }
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const px = x0 + dx * t, py = y0 + dy * t;
      fillCircle(px, py, 1.15, 5);
    }
  }
  function drawText(str, x0, y0, scale, col) {
    const up = String(str).toUpperCase();
    let curX = x0;
    for (let i = 0; i < up.length; i++) {
      const glyph = FONT5X7[up[i]] || FONT5X7[' '];
      for (let gy = 0; gy < 7; gy++) {
        const rowBits = glyph[gy];
        for (let gx = 0; gx < 5; gx++) {
          if ((rowBits >> (4 - gx)) & 1) {
            fillRect(curX + gx * scale, y0 + gy * scale, scale, scale, col);
          }
        }
      }
      curX += 6 * scale;
    }
  }

  const b64Chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  function decodeB64Stars(b64) {
    const out = [];
    let buf = 0, bits = 0;
    for (let i = 0; i < b64.length; i++) {
      const c = b64[i];
      if (c === '=') break;
      buf = (buf << 6) | b64Chars.indexOf(c);
      bits += 6;
      if (bits >= 8) { bits -= 8; out.push((buf >> bits) & 0xff); }
    }
    return out;
  }
  const starBytes = decodeB64Stars(patchStars);
  function drawSkyPanel(ox, oy, sz, edges, optTitle) {
    fillRect(ox, oy, sz, sz, 1);
    strokeRect(ox - 1, oy - 1, sz + 2, sz + 2, 2);
    const margin = Math.round(0.10 * sz);
    const usable = sz - 2 * margin;
    const active = {};
    for (let i = 0; i < edges.length; i++) {
      active[edges[i][0]] = true;
      active[edges[i][1]] = true;
    }
    const pts = [];
    for (let i = 0, si = 0; si < starBytes.length; i++, si += 3) {
      const xn = (starBytes[si] - 125) / 125.0;
      const yn = (starBytes[si + 1] - 125) / 125.0;
      const vm = (starBytes[si + 2] - 20) / 10.0;
      const px = ox + margin + 0.5 * (xn + 1.0) * usable;
      const py = oy + margin + 0.5 * (1.0 - yn) * usable;
      pts.push([px, py, vm]);
      if (!active[i]) {
        const r = Math.max(1.0, Math.min(3.2, (7.4 - 0.9 * vm) * 0.38));
        fillCircle(px, py, r, 3);
      }
    }
    for (let i = 0; i < edges.length; i++) {
      const u = edges[i][0], v = edges[i][1];
      if (u < pts.length && v < pts.length) {
        drawThickLine(pts[u][0], pts[u][1], pts[v][0], pts[v][1]);
      }
    }
    for (let i = 0; i < pts.length; i++) {
      if (active[i]) {
        const r = Math.max(2.0, Math.min(4.6, (8.2 - 0.9 * pts[i][2]) * 0.48));
        fillCircle(pts[i][0], pts[i][1], r + 0.7, 5);
        fillCircle(pts[i][0], pts[i][1], r, 6);
      }
    }
    drawText(optTitle, ox + 6, oy + sz + 10, 2, 5);
  }

  drawText('ITEM ' + itemIdx + '/60  -  SAME NIGHT-SKY STAR FIELD', 14, 10, 2, 7);
  drawSkyPanel(14, 32, 286, edgesA, 'OPTION A: ' + labelA);
  drawSkyPanel(320, 32, 286, edgesB, 'OPTION B: ' + labelB);

  return encodeIndexedPNG(W, H, pix, PALETTE);
}

function encodeIndexedPNG(w, h, pix, palette) {
  // Build raw scanlines (1 filter byte 0 + w palette indices per row)
  const rawLen = h * (1 + w);
  const raw = new Uint8Array(rawLen);
  let p = 0;
  for (let y = 0; y < h; y++) {
    raw[p++] = 0; // Filter type 0 (None)
    raw.set(pix.subarray(y * w, (y + 1) * w), p);
    p += w;
  }

  // Wrap raw scanlines in valid zlib stream using stored deflate blocks (BTYPE=00)
  const maxBlk = 65535;
  const numBlks = Math.ceil(rawLen / maxBlk);
  const zLen = 2 + rawLen + numBlks * 5 + 4;
  const z = new Uint8Array(zLen);
  let zp = 0;
  z[zp++] = 0x78; z[zp++] = 0x01; // zlib header (CMF/FLG)

  let s1 = 1, s2 = 0;
  for (let i = 0; i < rawLen; i++) {
    s1 = (s1 + raw[i]) % 65521;
    s2 = (s2 + s1) % 65521;
  }

  let rem = rawLen, off = 0;
  while (rem > 0) {
    const blk = Math.min(rem, maxBlk);
    const isLast = (rem - blk === 0) ? 1 : 0;
    z[zp++] = isLast;
    z[zp++] = blk & 0xff; z[zp++] = (blk >> 8) & 0xff;
    const nlen = (~blk) & 0xffff;
    z[zp++] = nlen & 0xff; z[zp++] = (nlen >> 8) & 0xff;
    z.set(raw.subarray(off, off + blk), zp);
    zp += blk; off += blk; rem -= blk;
  }
  const adler = ((s2 << 16) | s1) >>> 0;
  z[zp++] = (adler >>> 24) & 0xff;
  z[zp++] = (adler >>> 16) & 0xff;
  z[zp++] = (adler >>> 8) & 0xff;
  z[zp++] = adler & 0xff;

  // CRC32 table
  const crcTab = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    crcTab[n] = c >>> 0;
  }
  function crc32(buf, start, len) {
    let c = 0xffffffff;
    for (let i = start; i < start + len; i++) c = crcTab[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }

  function makeChunk(typeStr, data) {
    const out = new Uint8Array(12 + data.length);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, data.length, false);
    for (let i = 0; i < 4; i++) out[4 + i] = typeStr.charCodeAt(i);
    out.set(data, 8);
    dv.setUint32(8 + data.length, crc32(out, 4, 4 + data.length), false);
    return out;
  }

  const ihdr = new Uint8Array(13);
  const idv = new DataView(ihdr.buffer);
  idv.setUint32(0, w, false);
  idv.setUint32(4, h, false);
  ihdr[8] = 8; // 8-bit indexed
  ihdr[9] = 3; // color type 3 = indexed palette

  const plte = new Uint8Array(palette.length * 3);
  for (let i = 0; i < palette.length; i++) {
    plte[i * 3] = palette[i][0];
    plte[i * 3 + 1] = palette[i][1];
    plte[i * 3 + 2] = palette[i][2];
  }

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const cIHDR = makeChunk('IHDR', ihdr);
  const cPLTE = makeChunk('PLTE', plte);
  const cIDAT = makeChunk('IDAT', z);
  const cIEND = makeChunk('IEND', new Uint8Array(0));

  const total = sig.length + cIHDR.length + cPLTE.length + cIDAT.length + cIEND.length;
  const png = new Uint8Array(total);
  let pos = 0;
  for (const part of [sig, cIHDR, cPLTE, cIDAT, cIEND]) {
    png.set(part, pos);
    pos += part.length;
  }
  return png;
}

