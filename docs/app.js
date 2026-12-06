/* ==========================================================================
   Student Marks Analysing System - Interactive Browser Engine
   Mirrors src/data_loader.py, src/analyzer.py, and src/visualizer.py
   ========================================================================== */

const GRADE_ORDER = ["A+", "A", "B", "C", "D", "E", "F"];
const GRADE_COLORS = {
  "A+": "#10B981",
  "A": "#059669",
  "B": "#0284C7",
  "C": "#6366F1",
  "D": "#EAB308",
  "E": "#F97316",
  "F": "#EF4444",
};

const RISK_COLORS = {
  "Low / On-Track": "#10B981",
  "Moderate Risk": "#F59E0B",
  "High Risk": "#EF4444",
};

const SUBJECT_PALETTE = [
  "#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6", "#14B8A6"
];

const state = {
  mode: "demo",
  rawRows: [],
  uploadedRows: null,
  generatedRows: null,
  cleanedRows: [],
  processedRows: [],
  filteredRows: [],
  subjectCols: [],
  subjectStats: [],
  imputedCount: 0,
  passMark: 40,
  imputeStrategy: "mean",
  zThreshold: 2.0,
  filterSection: "All",
  filterGender: "All",
  filterRisk: "All",
  activeTab: "overview",
  searchQuery: "",
};

// --- DOM Helpers ---
const $ = (id) => document.getElementById(id);

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function round(num, digits = 2) {
  if (!Number.isFinite(num)) return 0;
  const factor = 10 ** digits;
  return Math.round((num + Number.EPSILON) * factor) / factor;
}

// --- Seeded PRNG for Benchmark Generator ---
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng, mean = 0, std = 1) {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z * std;
}

function randBeta(rng, a, b) {
  const gamma = (k) => {
    let sum = 0;
    for (let i = 0; i < k; i++) sum -= Math.log(Math.max(rng(), 1e-12));
    return sum;
  };
  const x = gamma(a);
  const y = gamma(b);
  return x / (x + y);
}

function clip(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

function generateSampleData(numStudents = 120, seed = 42) {
  const rng = mulberry32(Number(seed) || 42);
  const firstNames = [
    "Aarav", "Ananya", "Rohan", "Priya", "Rahul", "Sneha", "Aditya", "Pooja",
    "Vikram", "Neha", "Arjun", "Kavya", "Siddharth", "Ishita", "Karan", "Tanvi",
    "Amit", "Divya", "Manish", "Riya", "Varun", "Shreya", "Naveen", "Meera",
    "Akash", "Swati", "Suresh", "Bhavna", "Gaurav", "Simran", "Deepak", "Anjali"
  ];
  const lastNames = [
    "Sharma", "Verma", "Gupta", "Malhotra", "Mehta", "Patel", "Reddy", "Nair",
    "Chopra", "Iyer", "Rao", "Joshi", "Bhatia", "Deshmukh", "Singhal", "Kumar",
    "Saxena", "Kapoor", "Agarwal", "Bose", "Menon", "Choudhury", "Das", "Pandey"
  ];
  const sections = ["Section A", "Section B", "Section C"];
  const rows = [];

  for (let i = 0; i < numStudents; i++) {
    const fn = firstNames[Math.floor(rng() * firstNames.length)];
    const ln = lastNames[Math.floor(rng() * lastNames.length)];
    const gender = rng() < 0.52 ? "Male" : "Female";
    const sr = rng();
    const section = sr < 0.35 ? sections[0] : sr < 0.7 ? sections[1] : sections[2];
    const attendance = clip(round(55 + randBeta(rng, 7, 2) * 43, 1), 45.0, 100.0);
    const aptitude = randNormal(rng, 0, 1);
    const attFactor = (attendance - 75.0) / 25.0;

    const math = clip(Math.round(68 + 14 * aptitude + 4 * attFactor + randNormal(rng, 0, 7)), 20, 100);
    const physics = clip(Math.round(65 + 13 * aptitude + 3 * attFactor + 0.3 * (math - 68) + randNormal(rng, 0, 6)), 20, 100);
    const chemistry = clip(Math.round(70 + 11 * aptitude + 4 * attFactor + randNormal(rng, 0, 8)), 25, 100);
    const cs = clip(Math.round(72 + 15 * aptitude + 3 * attFactor + 0.25 * (math - 68) + randNormal(rng, 0, 7)), 20, 100);
    const english = clip(Math.round(74 + 8 * aptitude + 2 * attFactor + randNormal(rng, 0, 9)), 30, 100);

    rows.push({
      Student_ID: `STU${1001 + i}`,
      Name: `${fn} ${ln}`,
      Gender: gender,
      Section: section,
      Attendance_Pct: attendance,
      Mathematics: math,
      Physics: physics,
      Chemistry: chemistry,
      Computer_Science: cs,
      English: english,
    });
  }

  if (numStudents >= 10) {
    Object.assign(rows[0], {
      Attendance_Pct: 97.5,
      Mathematics: 98, Physics: 96, Chemistry: 95, Computer_Science: 99, English: 94
    });
    Object.assign(rows[1], {
      Attendance_Pct: 52.0,
      Mathematics: 32, Physics: 28, Chemistry: 41, Computer_Science: 35, English: 45
    });
    rows[5].Chemistry = "";
    rows[8].Physics = "";
  }
  return rows;
}

// --- CSV Parser ---
function parseCSV(text) {
  const lines = [];
  let row = [];
  let cur = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const next = text[i + 1];
    if (inQuotes) {
      if (ch === '"' && next === '"') {
        cur += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cur.trim());
      cur = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && next === "\n") i++;
      row.push(cur.trim());
      if (row.some((cell) => cell !== "")) lines.push(row);
      row = [];
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.length > 0 || row.length > 0) {
    row.push(cur.trim());
    if (row.some((cell) => cell !== "")) lines.push(row);
  }
  if (lines.length < 2) return [];

  const headers = lines[0].map((h) => h.trim());
  return lines.slice(1).map((cells) => {
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = cells[idx] !== undefined ? cells[idx] : "";
    });
    return obj;
  });
}

// --- Statistical Helpers ---
function mean(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 !== 0 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function percentile(arr, p) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const idx = (p / 100) * (s.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return s[lo];
  return s[lo] + (s[hi] - s[lo]) * (idx - lo);
}

function sampleStd(arr) {
  if (arr.length <= 1) return 0;
  const m = mean(arr);
  const sumSq = arr.reduce((acc, v) => acc + (v - m) ** 2, 0);
  return Math.sqrt(sumSq / (arr.length - 1));
}

function sampleSkewness(arr) {
  if (arr.length < 3) return 0;
  const std = sampleStd(arr);
  if (std === 0) return 0;
  const m = mean(arr);
  const m3 = arr.reduce((acc, v) => acc + (v - m) ** 3, 0) / arr.length;
  return m3 / (std ** 3);
}

function pearsonCorr(x, y) {
  if (x.length < 2 || x.length !== y.length) return 0;
  const mx = mean(x);
  const my = mean(y);
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < x.length; i++) {
    const a = x[i] - mx;
    const b = y[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  const denom = Math.sqrt(dx * dy);
  return denom === 0 ? 0 : num / denom;
}

function linearRegression(x, y) {
  if (x.length < 2) return null;
  const mx = mean(x);
  const my = mean(y);
  let num = 0;
  let den = 0;
  for (let i = 0; i < x.length; i++) {
    num += (x[i] - mx) * (y[i] - my);
    den += (x[i] - mx) ** 2;
  }
  if (den === 0) return null;
  const slope = num / den;
  const intercept = my - slope * mx;
  return { slope, intercept };
}

// --- Data Cleaning & Validation (DataLoader.clean_and_validate) ---
function cleanAndValidate(rawRows, imputeStrategy = "mean") {
  if (!rawRows || !rawRows.length) {
    return { cleaned: [], subjectCols: [], imputedCount: 0 };
  }

  const nonSubjectNames = new Set([
    "student_id", "id", "roll_no", "rollno", "roll", "name", "student_name",
    "gender", "sex", "section", "class", "grade", "attendance", "attendance_pct",
    "attendance_percentage", "total", "average", "percentage", "gpa", "rank", "status"
  ]);

  const cols = Object.keys(rawRows[0]).map((c) => c.trim());
  const cleaned = rawRows.map((r) => {
    const out = {};
    Object.entries(r).forEach(([k, v]) => {
      out[k.trim()] = typeof v === "string" ? v.trim() : v;
    });
    return out;
  });

  // Detect numeric subject columns
  let subjectCols = cols.filter((c) => {
    if (nonSubjectNames.has(c.toLowerCase())) return false;
    let numericHits = 0;
    let nonEmpty = 0;
    for (const row of cleaned) {
      const v = row[c];
      if (v !== "" && v !== null && v !== undefined) {
        nonEmpty++;
        if (Number.isFinite(Number(v))) numericHits++;
      }
    }
    return nonEmpty > 0 && numericHits / nonEmpty >= 0.6;
  });

  if (!subjectCols.length) {
    subjectCols = cols.filter((c) => {
      const lc = c.toLowerCase();
      if (lc.includes("attendance") || lc.includes("id")) return false;
      return cleaned.some((r) => r[c] !== "" && Number.isFinite(Number(r[c])));
    });
  }

  let imputedCount = 0;
  for (const subj of subjectCols) {
    const validVals = [];
    for (const row of cleaned) {
      const raw = row[subj];
      const num = raw === "" || raw === null || raw === undefined ? NaN : Number(raw);
      if (Number.isFinite(num)) validVals.push(num);
    }

    let fillVal = 0;
    if (imputeStrategy === "mean" && validVals.length) fillVal = round(mean(validVals), 1);
    else if (imputeStrategy === "median" && validVals.length) fillVal = round(median(validVals), 1);
    else fillVal = 0.0;

    for (const row of cleaned) {
      const raw = row[subj];
      const num = raw === "" || raw === null || raw === undefined ? NaN : Number(raw);
      if (!Number.isFinite(num)) {
        row[subj] = clip(fillVal, 0, 100);
        imputedCount++;
      } else {
        row[subj] = clip(num, 0, 100);
      }
    }
  }

  // Ensure Student_ID, Name, Attendance_Pct
  const idKey = cols.find((c) => c.toLowerCase().includes("id") || c.toLowerCase().includes("roll"));
  const nameKey = cols.find((c) => c.toLowerCase().includes("name"));
  const attKey = cols.find((c) => c.toLowerCase().includes("attendance"));

  cleaned.forEach((row, idx) => {
    if (row.Student_ID === undefined || row.Student_ID === "") {
      row.Student_ID = idKey && row[idKey] !== "" ? String(row[idKey]) : `STU${1001 + idx}`;
    }
    if (row.Name === undefined || row.Name === "") {
      row.Name = nameKey && row[nameKey] !== "" ? String(row[nameKey]) : `Student ${idx + 1}`;
    }
    if (row.Attendance_Pct === undefined) {
      const rawAtt = attKey ? Number(row[attKey]) : NaN;
      row.Attendance_Pct = Number.isFinite(rawAtt) ? rawAtt : 85.0;
    } else {
      const rawAtt = Number(row.Attendance_Pct);
      row.Attendance_Pct = Number.isFinite(rawAtt) ? rawAtt : 85.0;
    }
  });

  return { cleaned, subjectCols, imputedCount };
}

// --- Core Analytics Engine (MarksAnalyzer) ---
function processDataset(cleaned, subjectCols, passMark) {
  if (!cleaned.length || !subjectCols.length) return [];

  const maxPossible = subjectCols.length * 100;
  const processed = cleaned.map((row) => {
    const out = { ...row };
    let total = 0;
    let failedCount = 0;

    for (const subj of subjectCols) {
      const val = Number(out[subj]) || 0;
      total += val;
      if (val < passMark) failedCount++;
    }

    const roundedTotal = round(total, 2);
    const pct = maxPossible > 0 ? round((total / maxPossible) * 100, 2) : 0;

    let grade = "F";
    let gpa = 0.0;
    if (pct >= 90) { grade = "A+"; gpa = 10.0; }
    else if (pct >= 80) { grade = "A"; gpa = 9.0; }
    else if (pct >= 70) { grade = "B"; gpa = 8.0; }
    else if (pct >= 60) { grade = "C"; gpa = 7.0; }
    else if (pct >= 50) { grade = "D"; gpa = 6.0; }
    else if (pct >= 40) { grade = "E"; gpa = 5.0; }

    const att = Number.isFinite(Number(out.Attendance_Pct)) ? Number(out.Attendance_Pct) : 85.0;
    const rawRisk =
      failedCount * 35.0 +
      (att < 75.0 ? (75.0 - att) * 1.5 : 0.0) +
      (pct < 50.0 ? (50.0 - pct) * 1.2 : 0.0);
    const riskScore = round(clip(rawRisk, 0, 100), 1);

    let academicRisk = "Low / On-Track";
    if (riskScore >= 40.0 || failedCount >= 2) academicRisk = "High Risk";
    else if (riskScore >= 20.0 || failedCount === 1 || att < 70.0) academicRisk = "Moderate Risk";

    out.Total_Marks = roundedTotal;
    out.Percentage = pct;
    out.Grade = grade;
    out.GPA = gpa;
    out.Failed_Subject_Count = failedCount;
    out.Result_Status = failedCount === 0 ? "Passed" : "Failed";
    out.Risk_Score = riskScore;
    out.Academic_Risk = academicRisk;
    return out;
  });

  // Min rank descending & Percentile rank
  const allPcts = processed.map((r) => r.Percentage);
  const sortedDesc = [...allPcts].sort((a, b) => b - a);

  processed.forEach((row) => {
    row.Rank = sortedDesc.indexOf(row.Percentage) + 1;
    const strictlyBelow = allPcts.filter((p) => p < row.Percentage).length;
    row.Percentile_Rank = round((strictlyBelow / allPcts.length) * 100, 1);
  });

  return processed;
}

function computeKPIs(rows) {
  const n = rows.length;
  if (!n) {
    return {
      total: 0, passed: 0, failed: 0, passPct: 0,
      avg: 0, median: 0, topName: "N/A", topScore: 0, highRisk: 0
    };
  }
  const passed = rows.filter((r) => r.Result_Status === "Passed").length;
  const pcts = rows.map((r) => r.Percentage);
  const top = [...rows].sort((a, b) => b.Percentage - a.Percentage)[0];
  return {
    total: n,
    passed,
    failed: n - passed,
    passPct: round((passed / n) * 100, 1),
    avg: round(mean(pcts), 2),
    median: round(median(pcts), 2),
    topName: top.Name,
    topScore: top.Percentage,
    highRisk: rows.filter((r) => r.Academic_Risk === "High Risk").length,
  };
}

function computeSubjectStats(rows, subjectCols, passMark) {
  const stats = subjectCols.map((subj) => {
    const arr = rows.map((r) => Number(r[subj]) || 0);
    const n = arr.length;
    if (!n) {
      return {
        Subject: subj.replace(/_/g, " "), Subject_Key: subj,
        Mean: 0, Median: 0, Std_Dev: 0, Variance: 0, Min: 0, Max: 0,
        Range: 0, Q1: 0, Q3: 0, IQR: 0, Skewness: 0, Pass_Rate_Pct: 0, Difficulty_Index: 0
      };
    }
    const m = mean(arr);
    const med = median(arr);
    const std = sampleStd(arr);
    const minV = Math.min(...arr);
    const maxV = Math.max(...arr);
    const q1 = percentile(arr, 25);
    const q3 = percentile(arr, 75);
    const passRate = (arr.filter((v) => v >= passMark).length / n) * 100;
    const diffIdx = (100 - m) * 0.6 + (100 - passRate) * 0.4;

    return {
      Subject: subj.replace(/_/g, " "),
      Subject_Key: subj,
      Mean: round(m, 2),
      Median: round(med, 2),
      Std_Dev: round(std, 2),
      Variance: round(std ** 2, 2),
      Min: round(minV, 1),
      Max: round(maxV, 1),
      Range: round(maxV - minV, 1),
      Q1: round(q1, 1),
      Q3: round(q3, 1),
      IQR: round(q3 - q1, 1),
      Skewness: round(sampleSkewness(arr), 2),
      Pass_Rate_Pct: round(passRate, 1),
      Difficulty_Index: round(diffIdx, 1),
    };
  });
  return stats.sort((a, b) => b.Difficulty_Index - a.Difficulty_Index);
}

function computeSectionSummary(rows) {
  if (!rows.length || rows[0].Section === undefined) return [];
  const groups = new Map();
  rows.forEach((r) => {
    const key = r.Section || "Unassigned";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  });

  return [...groups.entries()]
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([section, items]) => {
      const pcts = items.map((i) => i.Percentage);
      const passed = items.filter((i) => i.Result_Status === "Passed").length;
      return {
        Section: section,
        Student_Count: items.length,
        Average_Percentage: round(mean(pcts), 2),
        Median_Percentage: round(median(pcts), 2),
        Pass_Percentage: round((passed / items.length) * 100, 1),
        Highest_Percentage: round(Math.max(...pcts), 2),
        High_Risk_Count: items.filter((i) => i.Academic_Risk === "High Risk").length,
      };
    });
}

function detectOutliersZScore(rows, subjectCols, threshold) {
  const outliers = [];
  for (const subj of subjectCols) {
    const arr = rows.map((r) => Number(r[subj]) || 0);
    if (arr.length <= 1) continue;
    const m = mean(arr);
    const std = sampleStd(arr);
    if (std === 0) continue;

    rows.forEach((row, idx) => {
      const z = (arr[idx] - m) / std;
      if (Math.abs(z) >= threshold) {
        outliers.push({
          Student_ID: row.Student_ID,
          Name: row.Name,
          Subject: subj.replace(/_/g, " "),
          Score: arr[idx],
          Subject_Mean: round(m, 1),
          Z_Score: round(z, 2),
          Anomaly_Type: z > 0 ? "High Outlier" : "Low Outlier",
        });
      }
    });
  }
  return outliers.sort((a, b) => Math.abs(b.Z_Score) - Math.abs(a.Z_Score));
}

// --- Rendering & Charts ---
const plotConfig = { responsive: true, displayModeBar: true, displaylogo: false };

function renderKPIs(rows, subjectCols) {
  const k = computeKPIs(rows);
  $("kpiTotal").textContent = k.total;
  $("kpiSubjects").textContent = `${subjectCols.length} Subjects`;

  $("kpiAverage").textContent = `${k.avg}%`;
  $("kpiMedian").textContent = `Median: ${k.median}%`;

  $("kpiPassPct").textContent = `${k.passPct}%`;
  const passBadge = $("kpiPassSplit");
  passBadge.textContent = `${k.passed} Passed / ${k.failed} Failed`;
  passBadge.className = `metric-badge ${k.passPct >= 75 ? "badge-success" : "badge-warning"}`;

  $("kpiTopScore").textContent = `${k.topScore}%`;
  $("kpiTopName").textContent = k.topName;

  $("kpiHighRisk").textContent = k.highRisk;
  const riskBadge = $("kpiRiskLabel");
  riskBadge.className = `metric-badge ${k.highRisk > 0 ? "badge-danger" : "badge-success"}`;
  riskBadge.textContent = k.highRisk > 0 ? "Requires Support" : "All Clear";
}

function renderOverviewTab(filtered, processed) {
  // Grade distribution
  const counts = GRADE_ORDER.map((g) => filtered.filter((r) => r.Grade === g).length);
  const total = filtered.length || 1;
  const texts = counts.map((c) => (c > 0 ? `${c} (${round((c / total) * 100, 1)}%)` : ""));

  Plotly.newPlot("chartGradeDist", [{
    type: "bar",
    x: GRADE_ORDER,
    y: counts,
    text: texts,
    textposition: "auto",
    marker: {
      color: GRADE_ORDER.map((g) => GRADE_COLORS[g]),
      line: { color: "#ffffff", width: 1.5 },
    },
    hovertemplate: "<b>Grade %{x}</b><br>Students: %{y}<br>Share: %{text}<extra></extra>",
  }], {
    title: "<b>Grade Distribution Breakdown</b>",
    xaxis: { title: "Letter Grade" },
    yaxis: { title: "Number of Students" },
    margin: { l: 45, r: 20, t: 50, b: 45 },
    height: 370,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
  }, plotConfig);

  // Risk donut
  const riskLevels = ["Low / On-Track", "Moderate Risk", "High Risk"];
  const riskCounts = riskLevels.map((lvl) => filtered.filter((r) => r.Academic_Risk === lvl).length);
  Plotly.newPlot("chartRiskDist", [{
    type: "pie",
    labels: riskLevels,
    values: riskCounts,
    hole: 0.45,
    marker: {
      colors: riskLevels.map((lvl) => RISK_COLORS[lvl]),
      line: { color: "#ffffff", width: 2 },
    },
    textinfo: "label+percent+value",
  }], {
    title: "<b>Student Academic Risk Assessment</b>",
    margin: { l: 20, r: 20, t: 50, b: 20 },
    height: 370,
    paper_bgcolor: "rgba(0,0,0,0)",
  }, plotConfig);

  // Section summary table
  const secRows = computeSectionSummary(processed);
  const wrap = $("sectionSummaryWrap");
  if (secRows.length > 1) {
    wrap.classList.remove("hidden");
    renderTable("sectionTable",
      ["Section", "Students", "Avg %", "Median %", "Pass %", "Highest %", "High Risk"],
      secRows.map((r) => [
        `<strong>${escapeHtml(r.Section)}</strong>`,
        r.Student_Count,
        `${r.Average_Percentage}%`,
        `${r.Median_Percentage}%`,
        `${r.Pass_Percentage}%`,
        `${r.Highest_Percentage}%`,
        r.High_Risk_Count > 0
          ? `<span class="pill pill-red">${r.High_Risk_Count}</span>`
          : `<span class="pill pill-green">0</span>`
      ])
    );
  } else {
    wrap.classList.add("hidden");
  }
}

function renderSubjectsTab(filtered, subjectStats, subjectCols) {
  const boxTraces = subjectCols.map((subj, idx) => ({
    type: "box",
    name: subj.replace(/_/g, " "),
    y: filtered.map((r) => Number(r[subj]) || 0),
    boxpoints: "outliers",
    marker: { color: SUBJECT_PALETTE[idx % SUBJECT_PALETTE.length] },
  }));

  Plotly.newPlot("chartSubjectBox", boxTraces, {
    title: "<b>Subject Marks Spread & Dispersion (Box & Whisker)</b>",
    yaxis: { title: "Marks (out of 100)", range: [0, 105] },
    showlegend: false,
    margin: { l: 48, r: 16, t: 50, b: 55 },
    height: 390,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
  }, plotConfig);

  const sortedAsc = [...subjectStats].sort((a, b) => a.Difficulty_Index - b.Difficulty_Index);
  Plotly.newPlot("chartDifficulty", [{
    type: "bar",
    orientation: "h",
    x: sortedAsc.map((s) => s.Difficulty_Index),
    y: sortedAsc.map((s) => s.Subject),
    text: sortedAsc.map((s) => s.Difficulty_Index),
    textposition: "outside",
    marker: {
      color: sortedAsc.map((s) => s.Difficulty_Index),
      colorscale: "Reds",
    },
  }], {
    title: "<b>Subject Difficulty Index (Higher = More Challenging)</b>",
    xaxis: { title: "Difficulty Score (0-100)", range: [0, Math.max(55, ...sortedAsc.map((s) => s.Difficulty_Index + 10))] },
    margin: { l: 130, r: 30, t: 50, b: 45 },
    height: 390,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
  }, plotConfig);

  renderTable("subjectStatsTable",
    ["Subject", "Mean", "Median", "Std Dev", "Variance", "Min", "Max", "Range", "IQR", "Skewness", "Pass Rate %", "Difficulty Index"],
    subjectStats.map((s) => [
      `<strong>${escapeHtml(s.Subject)}</strong>`,
      s.Mean, s.Median, s.Std_Dev, s.Variance,
      s.Min, s.Max, s.Range, s.IQR, s.Skewness,
      `${s.Pass_Rate_Pct}%`,
      `<span class="pill ${s.Difficulty_Index >= 35 ? "pill-red" : s.Difficulty_Index >= 25 ? "pill-amber" : "pill-green"}">${s.Difficulty_Index}</span>`
    ])
  );
}

function renderCorrelationsTab(filtered, processed, subjectCols) {
  const corrCols = [...subjectCols];
  if (processed.length && processed[0].Attendance_Pct !== undefined) {
    corrCols.push("Attendance_Pct");
  }
  const labels = corrCols.map((c) => c.replace(/_/g, " "));
  const vectors = corrCols.map((c) => processed.map((r) => Number(r[c]) || 0));
  const z = vectors.map((va) => vectors.map((vb) => round(pearsonCorr(va, vb), 2)));

  Plotly.newPlot("chartCorrHeatmap", [{
    type: "heatmap",
    z,
    x: labels,
    y: labels,
    colorscale: "Tealgrn",
    zmin: -1,
    zmax: 1,
    text: z.map((row) => row.map((v) => v.toFixed(2))),
    texttemplate: "%{text}",
    hoverongaps: false,
  }], {
    title: "<b>Inter-Subject & Attendance Correlation Matrix</b>",
    margin: { l: 120, r: 20, t: 50, b: 90 },
    height: 420,
    paper_bgcolor: "rgba(0,0,0,0)",
  }, plotConfig);

  // Scatter by Grade + OLS trendline
  const traces = GRADE_ORDER
    .map((g) => {
      const pts = filtered.filter((r) => r.Grade === g);
      if (!pts.length) return null;
      return {
        type: "scatter",
        mode: "markers",
        name: `Grade ${g}`,
        x: pts.map((p) => p.Attendance_Pct),
        y: pts.map((p) => p.Percentage),
        text: pts.map((p) => `${p.Name} (${p.Student_ID})<br>Status: ${p.Result_Status}`),
        marker: { color: GRADE_COLORS[g], size: 9, opacity: 0.85, line: { color: "#fff", width: 1 } },
        hovertemplate: "%{text}<br>Attendance: %{x}%<br>Overall: %{y}%<extra></extra>",
      };
    })
    .filter(Boolean);

  const attAll = filtered.map((r) => r.Attendance_Pct);
  const pctAll = filtered.map((r) => r.Percentage);
  const reg = linearRegression(attAll, pctAll);
  if (reg && attAll.length >= 2) {
    const minX = Math.min(...attAll);
    const maxX = Math.max(...attAll);
    traces.push({
      type: "scatter",
      mode: "lines",
      name: "OLS Trendline",
      x: [minX, maxX],
      y: [reg.slope * minX + reg.intercept, reg.slope * maxX + reg.intercept],
      line: { color: "#0f172a", width: 2, dash: "dash" },
    });
  }

  Plotly.newPlot("chartAttendanceScatter", traces, {
    title: "<b>Attendance vs. Academic Performance Correlation</b>",
    xaxis: { title: "Attendance Percentage (%)" },
    yaxis: { title: "Overall Percentage (%)" },
    margin: { l: 50, r: 20, t: 50, b: 48 },
    height: 420,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
  }, plotConfig);

  const rAtt = attAll.length >= 2 ? round(pearsonCorr(attAll, pctAll), 3) : 0;
  $("corrInsight").innerHTML =
    `💡 <strong>Statistical Insight:</strong> Current Attendance vs. Overall Percentage correlation is <strong>r = ${rAtt}</strong>. An attendance correlation coefficient <em>r &gt; 0.5</em> highlights a strong relationship between lecture attendance and marks attainment.`;
}

function renderStudentTab(filtered, processed, subjectCols, passMark) {
  const picker = $("studentSelect");
  const body = $("studentProfileBody");
  const notice = $("studentEmptyNotice");

  if (!filtered.length) {
    body.classList.add("hidden");
    notice.classList.remove("hidden");
    picker.innerHTML = "";
    return;
  }

  body.classList.remove("hidden");
  notice.classList.add("hidden");

  const prevVal = picker.value;
  picker.innerHTML = filtered
    .map((r) => `<option value="${escapeHtml(r.Student_ID)}">${escapeHtml(r.Student_ID)} - ${escapeHtml(r.Name)}</option>`)
    .join("");
  if (prevVal && filtered.some((r) => r.Student_ID === prevVal)) {
    picker.value = prevVal;
  }

  updateSelectedStudent(picker.value, processed, subjectCols, passMark);
}

function updateSelectedStudent(studentId, processed, subjectCols, passMark) {
  const student = processed.find((r) => r.Student_ID === studentId);
  if (!student) return;

  $("stuPct").textContent = `${student.Percentage}%`;
  $("stuGrade").textContent = `Grade: ${student.Grade}`;
  $("stuRank").textContent = `Rank #${student.Rank}`;
  $("stuPercentile").textContent = `${student.Percentile_Rank}th Percentile`;
  $("stuGpa").textContent = `${student.GPA.toFixed(1)} / 10.0`;
  $("stuStatus").textContent = student.Result_Status;
  $("stuRisk").textContent = student.Academic_Risk;
  $("stuRiskScore").textContent = `Risk Score: ${student.Risk_Score}`;

  const categories = [];
  const stuVals = [];
  const classVals = [];
  const diagRows = [];

  for (const subj of subjectCols) {
    const label = subj.replace(/_/g, " ");
    const arr = processed.map((r) => Number(r[subj]) || 0);
    const m = mean(arr);
    const std = processed.length > 1 ? sampleStd(arr) : 1.0;
    const score = Number(student[subj]) || 0;
    const z = std > 0 ? round((score - m) / std, 2) : 0;
    const diff = score - m;

    categories.push(label);
    stuVals.push(score);
    classVals.push(round(m, 1));
    diagRows.push({ label, score, classMean: round(m, 1), diff, z });
  }

  const closedCats = [...categories, categories[0]];
  const closedStu = [...stuVals, stuVals[0]];
  const closedCls = [...classVals, classVals[0]];

  Plotly.newPlot("chartStudentRadar", [
    {
      type: "scatterpolar",
      r: closedCls,
      theta: closedCats,
      fill: "toself",
      name: "Class Average",
      fillcolor: "rgba(100, 116, 139, 0.2)",
      line: { color: "#64748B", dash: "dash", width: 2 },
    },
    {
      type: "scatterpolar",
      r: closedStu,
      theta: closedCats,
      fill: "toself",
      name: student.Name,
      fillcolor: "rgba(79, 70, 229, 0.28)",
      line: { color: "#4F46E5", width: 3 },
    }
  ], {
    polar: { radialaxis: { visible: true, range: [0, 100] } },
    title: `<b>Competency Radar: ${escapeHtml(student.Name)} vs Class</b>`,
    showlegend: true,
    legend: { orientation: "h", y: -0.18, x: 0.5, xanchor: "center" },
    margin: { l: 45, r: 45, t: 50, b: 55 },
    height: 420,
    paper_bgcolor: "rgba(0,0,0,0)",
  }, plotConfig);

  renderTable("studentDiagTable",
    ["Subject", "Marks", "Class Mean", "Deviation", "Z-Score", "Status"],
    diagRows.map((d) => [
      `<strong>${escapeHtml(d.label)}</strong>`,
      d.score,
      d.classMean,
      `${d.diff >= 0 ? "+" : ""}${d.diff.toFixed(1)}`,
      d.z,
      d.score >= passMark
        ? `<span class="pill pill-green">Passed</span>`
        : `<span class="pill pill-red">Failed</span>`
    ])
  );

  const byZ = [...diagRows].sort((a, b) => b.z - a.z);
  const best = byZ[0]?.label || "N/A";
  const weakest = byZ[byZ.length - 1]?.label || "N/A";

  $("stuStrengthBox").innerHTML = `🌟 <strong>Key Academic Strength:</strong> Top relative performance in <strong>${escapeHtml(best)}</strong>.`;
  const weakBox = $("stuWeaknessBox");
  if (weakest !== best) {
    weakBox.classList.remove("hidden");
    weakBox.innerHTML = `🎯 <strong>Growth &amp; Tutoring Focus:</strong> Opportunity for progress in <strong>${escapeHtml(weakest)}</strong>.`;
  } else {
    weakBox.classList.add("hidden");
  }
}

function renderRiskTab(filtered) {
  const high = filtered.filter((r) => r.Academic_Risk === "High Risk").length;
  const mod = filtered.filter((r) => r.Academic_Risk === "Moderate Risk").length;
  const lowAtt = filtered.filter((r) => Number(r.Attendance_Pct) < 75.0).length;

  $("riskHighCount").textContent = high;
  $("riskModCount").textContent = mod;
  $("riskLowAttCount").textContent = lowAtt;

  const atRisk = filtered
    .filter((r) => r.Academic_Risk === "High Risk" || r.Academic_Risk === "Moderate Risk")
    .sort((a, b) => b.Risk_Score - a.Risk_Score);

  const safeMsg = $("riskSafeMsg");
  const tableEl = $("riskTable");
  if (!atRisk.length) {
    safeMsg.classList.remove("hidden");
    tableEl.innerHTML = "";
    return;
  }
  safeMsg.classList.add("hidden");

  renderTable("riskTable",
    ["Student ID", "Name", "Section", "Attendance %", "Percentage", "Grade", "Failed Subjects", "Risk Score", "Academic Risk"],
    atRisk.map((r) => [
      escapeHtml(r.Student_ID),
      `<strong>${escapeHtml(r.Name)}</strong>`,
      escapeHtml(r.Section || "N/A"),
      `${r.Attendance_Pct}%`,
      `${r.Percentage}%`,
      escapeHtml(r.Grade),
      r.Failed_Subject_Count,
      r.Risk_Score,
      `<span class="pill ${r.Academic_Risk === "High Risk" ? "pill-red" : "pill-amber"}">${escapeHtml(r.Academic_Risk)}</span>`
    ])
  );
}

function renderOutliersTab(processed, subjectCols, zThreshold) {
  $("outlierHeading").textContent = `🔍 Statistical Anomaly Detection (Z-Score >= ${zThreshold.toFixed(1)})`;
  const outliers = detectOutliersZScore(processed, subjectCols, zThreshold);
  const emptyMsg = $("outlierEmptyMsg");
  const tableEl = $("outlierTable");

  if (!outliers.length) {
    emptyMsg.classList.remove("hidden");
    emptyMsg.textContent = `No statistical outliers detected with threshold |Z| >= ${zThreshold.toFixed(1)}. Adjust the sensitivity slider in the sidebar.`;
    tableEl.innerHTML = "";
    return;
  }
  emptyMsg.classList.add("hidden");

  renderTable("outlierTable",
    ["Student ID", "Name", "Subject", "Score", "Subject Mean", "Z-Score", "Anomaly Type"],
    outliers.map((o) => [
      escapeHtml(o.Student_ID),
      `<strong>${escapeHtml(o.Name)}</strong>`,
      escapeHtml(o.Subject),
      o.Score,
      o.Subject_Mean,
      o.Z_Score,
      `<span class="pill ${o.Anomaly_Type === "High Outlier" ? "pill-blue" : "pill-red"}">${escapeHtml(o.Anomaly_Type)}</span>`
    ])
  );
}

function renderDataStudioTab(filtered, subjectCols) {
  const q = state.searchQuery.trim().toLowerCase();
  const rows = q
    ? filtered.filter((r) =>
        String(r.Student_ID).toLowerCase().includes(q) ||
        String(r.Name).toLowerCase().includes(q) ||
        String(r.Grade).toLowerCase().includes(q) ||
        String(r.Academic_Risk).toLowerCase().includes(q) ||
        String(r.Section || "").toLowerCase().includes(q)
      )
    : filtered;

  const headers = [
    "Student_ID", "Name",
    ...(rows[0]?.Section !== undefined ? ["Section"] : []),
    ...(rows[0]?.Gender !== undefined ? ["Gender"] : []),
    "Attendance_Pct",
    ...subjectCols,
    "Total_Marks", "Percentage", "Grade", "GPA", "Rank", "Percentile_Rank", "Result_Status", "Risk_Score", "Academic_Risk"
  ];

  renderTable(
    "dataStudioTable",
    headers.map((h) => h.replace(/_/g, " ")),
    rows.map((r) =>
      headers.map((h) => {
        if (h === "Academic_Risk") {
          const cls = r[h] === "High Risk" ? "pill-red" : r[h] === "Moderate Risk" ? "pill-amber" : "pill-green";
          return `<span class="pill ${cls}">${escapeHtml(r[h])}</span>`;
        }
        if (h === "Result_Status") {
          return `<span class="pill ${r[h] === "Passed" ? "pill-green" : "pill-red"}">${escapeHtml(r[h])}</span>`;
        }
        return escapeHtml(r[h] ?? "");
      })
    )
  );
}

function renderTable(tableId, headers, rows) {
  const el = $(tableId);
  if (!el) return;
  const thead = `<thead><tr>${headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows.map((r) => `<tr>${r.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody>`;
  el.innerHTML = thead + tbody;
}

// --- Filters & Recompute Pipeline ---
function populateFilterDropdowns(processed) {
  const fill = (id, values, prev) => {
    const sel = $(id);
    sel.innerHTML = values.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
    sel.value = values.includes(prev) ? prev : "All";
    return sel.value;
  };

  const sections = ["All", ...new Set(processed.map((r) => r.Section).filter(Boolean))].sort((a, b) =>
    a === "All" ? -1 : b === "All" ? 1 : a.localeCompare(b)
  );
  const genders = ["All", ...new Set(processed.map((r) => r.Gender).filter(Boolean))].sort((a, b) =>
    a === "All" ? -1 : b === "All" ? 1 : a.localeCompare(b)
  );
  const risks = ["All", ...new Set(processed.map((r) => r.Academic_Risk).filter(Boolean))];

  state.filterSection = fill("filterSection", sections, state.filterSection);
  state.filterGender = fill("filterGender", genders, state.filterGender);
  state.filterRisk = fill("filterRisk", risks, state.filterRisk);
}

function showAlert(msg) {
  const box = $("alertBox");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
  } else {
    box.classList.remove("hidden");
    box.textContent = msg;
  }
}

function recomputeAndRender() {
  if (!state.rawRows.length) {
    showAlert("No dataset loaded yet. Upload a CSV/Excel sheet or choose the Demo Dataset.");
    return;
  }

  const { cleaned, subjectCols, imputedCount } = cleanAndValidate(state.rawRows, state.imputeStrategy);
  if (!subjectCols.length) {
    showAlert("No numeric subject mark columns could be detected in the provided dataset.");
    return;
  }
  showAlert("");

  state.cleanedRows = cleaned;
  state.subjectCols = subjectCols;
  state.imputedCount = imputedCount;
  state.processedRows = processDataset(cleaned, subjectCols, state.passMark);

  populateFilterDropdowns(state.processedRows);

  state.filteredRows = state.processedRows.filter((r) => {
    if (state.filterSection !== "All" && r.Section !== state.filterSection) return false;
    if (state.filterGender !== "All" && r.Gender !== state.filterGender) return false;
    if (state.filterRisk !== "All" && r.Academic_Risk !== state.filterRisk) return false;
    return true;
  });

  state.subjectStats = computeSubjectStats(state.processedRows, subjectCols, state.passMark);

  $("imputationStatus").textContent = `${state.processedRows.length} Students • ${imputedCount} Imputed (${state.imputeStrategy})`;

  renderKPIs(state.processedRows, subjectCols);
  renderOverviewTab(state.filteredRows, state.processedRows);
  renderSubjectsTab(state.filteredRows, state.subjectStats, subjectCols);
  renderCorrelationsTab(state.filteredRows, state.processedRows, subjectCols);
  renderStudentTab(state.filteredRows, state.processedRows, subjectCols, state.passMark);
  renderRiskTab(state.filteredRows);
  renderOutliersTab(state.processedRows, subjectCols, state.zThreshold);
  renderDataStudioTab(state.filteredRows, subjectCols);
}

// --- Exports ---
function downloadCSV() {
  if (!state.filteredRows.length) return;
  const cols = Object.keys(state.filteredRows[0]);
  const lines = [
    cols.join(","),
    ...state.filteredRows.map((row) =>
      cols.map((c) => {
        const s = String(row[c] ?? "");
        return s.includes(",") || s.includes('"') ? `"${s.replace(/"/g, '""')}"` : s;
      }).join(",")
    ),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  triggerDownload(blob, "student_marks_analysis_report.csv");
}

function downloadExcel() {
  if (!state.filteredRows.length) return;
  if (typeof XLSX === "undefined") {
    downloadCSV();
    return;
  }
  const wb = XLSX.utils.book_new();
  const wsStudents = XLSX.utils.json_to_sheet(state.filteredRows);
  const wsSubjects = XLSX.utils.json_to_sheet(state.subjectStats);
  XLSX.utils.book_append_sheet(wb, wsStudents, "Student_Analytics");
  XLSX.utils.book_append_sheet(wb, wsSubjects, "Subject_Statistics");
  XLSX.writeFile(wb, "student_marks_institutional_report.xlsx");
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// --- Data Source Loaders ---
async function loadDemoDataset() {
  try {
    const resp = await fetch("./sample_students.csv");
    if (!resp.ok) throw new Error("Fetch failed");
    const text = await resp.text();
    const parsed = parseCSV(text);
    state.rawRows = parsed.length ? parsed : generateSampleData(120, 42);
  } catch {
    state.rawRows = generateSampleData(120, 42);
  }
  recomputeAndRender();
}

function handleFileUpload(file) {
  if (!file) return;
  $("fileNameLabel").textContent = file.name;
  const reader = new FileReader();

  if (file.name.toLowerCase().endsWith(".csv")) {
    reader.onload = (e) => {
      state.uploadedRows = parseCSV(e.target.result);
      state.rawRows = state.uploadedRows;
      recomputeAndRender();
    };
    reader.readAsText(file);
  } else {
    reader.onload = (e) => {
      if (typeof XLSX === "undefined") {
        showAlert("Excel parser could not load. Please upload a CSV file.");
        return;
      }
      const wb = XLSX.read(new Uint8Array(e.target.result), { type: "array" });
      const firstSheet = wb.Sheets[wb.SheetNames[0]];
      state.uploadedRows = XLSX.utils.sheet_to_json(firstSheet, { defval: "" });
      state.rawRows = state.uploadedRows;
      recomputeAndRender();
    };
    reader.readAsArrayBuffer(file);
  }
}

// --- Event Wiring ---
function initEvents() {
  document.querySelectorAll('input[name="dataSource"]').forEach((radio) => {
    radio.addEventListener("change", (e) => {
      state.mode = e.target.value;
      $("uploadPanel").classList.toggle("hidden", state.mode !== "upload");
      $("generatePanel").classList.toggle("hidden", state.mode !== "generate");

      if (state.mode === "demo") {
        loadDemoDataset();
      } else if (state.mode === "upload") {
        if (state.uploadedRows?.length) {
          state.rawRows = state.uploadedRows;
          recomputeAndRender();
        } else {
          showAlert("Upload a .csv or .xlsx marks sheet in the sidebar to analyze.");
        }
      } else if (state.mode === "generate") {
        const count = Number($("genStudents").value);
        const seed = Number($("genSeed").value);
        state.generatedRows = generateSampleData(count, seed);
        state.rawRows = state.generatedRows;
        recomputeAndRender();
      }
    });
  });

  $("fileInput").addEventListener("change", (e) => handleFileUpload(e.target.files[0]));

  const updateGenerated = () => {
    const count = Number($("genStudents").value);
    $("genStudentsVal").textContent = count;
    const seed = Number($("genSeed").value);
    if (state.mode === "generate") {
      state.generatedRows = generateSampleData(count, seed);
      state.rawRows = state.generatedRows;
      recomputeAndRender();
    }
  };
  $("genStudents").addEventListener("input", updateGenerated);
  $("genSeed").addEventListener("change", updateGenerated);
  $("regenBtn").addEventListener("click", () => {
    $("genSeed").value = Number($("genSeed").value) + 1;
    updateGenerated();
  });

  $("passMark").addEventListener("input", (e) => {
    state.passMark = Number(e.target.value);
    $("passMarkVal").textContent = state.passMark;
    recomputeAndRender();
  });

  $("imputeStrategy").addEventListener("change", (e) => {
    state.imputeStrategy = e.target.value;
    recomputeAndRender();
  });

  $("zThreshold").addEventListener("input", (e) => {
    state.zThreshold = Number(e.target.value);
    $("zThresholdVal").textContent = state.zThreshold.toFixed(1);
    renderOutliersTab(state.processedRows, state.subjectCols, state.zThreshold);
  });

  $("filterSection").addEventListener("change", (e) => {
    state.filterSection = e.target.value;
    recomputeAndRender();
  });
  $("filterGender").addEventListener("change", (e) => {
    state.filterGender = e.target.value;
    recomputeAndRender();
  });
  $("filterRisk").addEventListener("change", (e) => {
    state.filterRisk = e.target.value;
    recomputeAndRender();
  });

  $("studentSelect").addEventListener("change", (e) => {
    updateSelectedStudent(e.target.value, state.processedRows, state.subjectCols, state.passMark);
  });

  $("dataSearchInput").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderDataStudioTab(state.filteredRows, state.subjectCols);
  });

  $("exportCsvBtn").addEventListener("click", downloadCSV);
  $("exportExcelBtn").addEventListener("click", downloadExcel);

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      state.activeTab = tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${tab}`);
      });
      // Trigger Plotly resize so newly visible charts fit container width
      setTimeout(() => {
        document.querySelectorAll(`#tab-${tab} .plotly-box`).forEach((el) => {
          if (window.Plotly) Plotly.Plots.resize(el);
        });
      }, 30);
    });
  });

  // Mobile sidebar drawer
  $("sidebarToggle").addEventListener("click", () => $("sidebar").classList.add("open"));
  $("sidebarClose").addEventListener("click", () => $("sidebar").classList.remove("open"));
}

// --- Boot ---
document.addEventListener("DOMContentLoaded", () => {
  initEvents();
  loadDemoDataset();
});
