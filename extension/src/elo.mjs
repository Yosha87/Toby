/*
 * Lichess / Chess.com rating -> FIDE equivalent, as in Toby (toby_rating_convert.py, conversion v2).
 * Data: ChessGoals, "Rating Comparison" (https://chessgoals.com/rating-comparison/).
 */
// Chess.com: blitz, bullet, rapid, USCF, FIDE (null: no data)
const CC = [[500, 550, 815, 925, null], [600, 615, 905, 1000, null], [700, 685, 995, 1075, null], [800, 760, 1085, 1150, null],
    [900, 840, 1170, 1220, null], [1000, 920, 1255, 1285, null], [1100, 1010, 1340, 1350, 1660], [1150, 1055, 1380, 1385, 1665],
    [1200, 1100, 1420, 1415, 1670], [1250, 1145, 1460, 1445, 1675], [1300, 1195, 1500, 1475, 1685], [1350, 1240, 1540, 1510, 1700],
    [1400, 1290, 1580, 1540, 1710], [1450, 1340, 1620, 1570, 1725], [1500, 1385, 1655, 1600, 1740], [1550, 1435, 1690, 1630, 1760],
    [1600, 1485, 1730, 1655, 1780], [1650, 1540, 1765, 1685, 1800], [1700, 1590, 1800, 1715, 1820], [1750, 1640, 1835, 1745, 1840],
    [1800, 1690, 1870, 1775, 1865], [1850, 1745, 1900, 1805, 1890], [1900, 1795, 1935, 1835, 1915], [1950, 1850, 1965, 1860, 1940],
    [2000, 1900, 1995, 1890, 1965], [2100, 2005, 2055, 1950, 2020], [2200, 2110, 2110, 2010, 2075], [2300, 2215, 2165, 2070, 2135],
    [2400, 2320, 2215, 2130, 2190], [2500, 2425, 2260, 2195, 2245], [2600, 2530, 2300, 2255, 2300], [2700, 2630, 2340, 2325, 2350],
    [2800, 2725, 2375, 2390, 2400], [2900, 2825, 2405, 2460, 2445], [3000, 2915, 2430, 2535, 2485]];
// Lichess: blitz, bullet, rapid, classical, USCF, FIDE
const LI = [[1090, 1060, 1290, 1505, 925, null], [1160, 1120, 1360, 1540, 1000, null], [1225, 1180, 1425, 1575, 1075, null],
    [1290, 1240, 1490, 1610, 1150, null], [1360, 1305, 1555, 1650, 1220, null], [1425, 1375, 1615, 1690, 1285, null],
    [1490, 1445, 1680, 1730, 1350, 1660], [1525, 1480, 1710, 1750, 1385, 1665], [1555, 1515, 1740, 1770, 1415, 1670],
    [1590, 1550, 1765, 1795, 1445, 1675], [1620, 1585, 1795, 1815, 1475, 1685], [1655, 1625, 1825, 1835, 1510, 1700],
    [1685, 1660, 1850, 1860, 1540, 1710], [1720, 1700, 1880, 1880, 1570, 1725], [1755, 1735, 1905, 1900, 1600, 1740],
    [1785, 1775, 1935, 1925, 1630, 1760], [1820, 1815, 1960, 1945, 1655, 1780], [1850, 1855, 1990, 1970, 1685, 1800],
    [1885, 1890, 2015, 1990, 1715, 1820], [1915, 1930, 2040, 2015, 1745, 1840], [1950, 1970, 2065, 2035, 1775, 1865],
    [1980, 2010, 2090, 2055, 1805, 1890], [2015, 2050, 2115, 2080, 1835, 1915], [2045, 2095, 2140, 2100, 1860, 1940],
    [2080, 2135, 2165, 2120, 1890, 1965], [2145, 2215, 2215, 2165, 1950, 2020], [2210, 2300, 2260, 2205, 2010, 2075],
    [2275, 2380, 2310, 2245, 2070, 2135], [2340, 2465, 2355, 2280, 2130, 2190], [2410, 2550, 2400, 2320, 2195, 2245],
    [2475, 2635, 2445, 2350, 2255, 2300], [2540, 2715, 2490, 2385, 2325, 2350], [2610, 2800, 2530, 2415, 2390, 2400],
    [2675, 2885, 2575, 2440, 2460, 2445], [2745, 2970, 2615, 2465, 2535, 2485]];
const COLS_LI = { blitz: 0, bullet: 1, rapid: 2, classical: 3 };
const COLS_CC = { blitz: 0, bullet: 1, rapid: 2 };

const paires = (t, c, y) => { const p = t.filter(r => r[y] != null).map(r => [r[c], r[y]]).sort((a, b) => a[0] - b[0]); return [p.map(x => x[0]), p.map(x => x[1])]; };
function interp(x, xs, ys) {
  const n = xs.length;
  if (x <= xs[0]) return ys[0] + (ys[1] - ys[0]) / (xs[1] - xs[0]) * (x - xs[0]);
  if (x >= xs[n - 1]) return ys[n - 1] + (ys[n - 1] - ys[n - 2]) / (xs[n - 1] - xs[n - 2]) * (x - xs[n - 1]);
  let k = 0; while (xs[k] <= x) k++; // bisect_right
  return ys[k - 1] + (ys[k] - ys[k - 1]) / (xs[k] - xs[k - 1]) * (x - xs[k - 1]);
}
const lin = (x, xs, ys) => (x < xs[0] ? ys[0] - (xs[0] - x) : interp(x, xs, ys));
const linInv = (y, xs, ys) => (y < ys[0] ? xs[0] - (ys[0] - y) : interp(y, ys, xs));
const ccUs = c => paires(CC, COLS_CC[c], 3), liUs = c => paires(LI, COLS_LI[c], 4);

// source: 'fide' | 'lichess' | 'chesscom'; cadence: 'classical' | 'rapid' | 'blitz' | 'bullet' (Chess.com has no classical: rapid is used, as in Siby)
export function versFide(elo, source, cadence) {
  if (source === 'chesscom') {
    const c = cadence in COLS_CC ? cadence : 'rapid';
    const [xs, ys] = paires(CC, COLS_CC[c], 4);
    if (elo >= xs[0]) return interp(elo, xs, ys);
    return lin(linInv(lin(elo, ...ccUs(c)), ...liUs(c)), ...paires(LI, COLS_LI[c], 5)); // (Lichess column of the same time control, bullet included)
  }
  // Lichess bullet: the blitz table, as in Toby 2's training data (toby_uci.strength_E, 2.1)
  if (source === 'lichess') return lin(elo, ...paires(LI, cadence === 'bullet' ? 0 : COLS_LI[cadence] ?? 0, 5));
  return elo;
}
// Toby plays "online" in bullet, and when the rating comes from a platform in rapid or blitz (toby_uci.venue, 2.1)
export const lieuDe = (source, cadence) => (cadence === 'bullet' || (source !== 'fide' && cadence !== 'classical') ? 'online' : 'otb');
