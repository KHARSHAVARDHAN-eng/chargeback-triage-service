import type { ScoreRequest } from "./types";

export const MAX_BATCH_CSV_ROWS = 500;

export const REQUIRED_BATCH_CSV_COLUMNS = [
  "tx_amount",
  "tx_hour",
  "account_age_days",
  "velocity_1h",
  "velocity_24h",
  "avg_amount_30d",
  "amount_vs_avg_ratio",
  "shipping_billing_mismatch",
  "device_reuse_count",
  "is_digital_goods",
  "prior_chargebacks",
  "country_risk_score",
  "estimated_margin",
  "estimated_ltv_loss",
] as const;

const ALLOWED_COLUMNS = new Set<string>([
  "transaction_id",
  "shipping_cost",
  "chargeback_fee",
  "review_cost",
  "review_accuracy",
  "ltv_loss_multiplier",
  "tx_timestamp",
  "timestamp",
  "is_fraud",
  ...REQUIRED_BATCH_CSV_COLUMNS,
]);

const FORBIDDEN_LEAKAGE_SUBSTRINGS = [
  "post_auth",
  "chargeback",
  "dispute",
  "refund",
  "settle",
  "fraud_confirm",
  "review_outcome",
  "analyst_decision",
  "auth_response",
  "processor_response",
  "gateway_response",
  "issuer_response",
  "cvv_response",
  "avs_response",
  "decline_reason",
  "final_decision",
] as const;

export interface BatchCostDefaults {
  chargeback_fee?: number;
  review_cost?: number;
  review_accuracy?: number;
  ltv_loss_multiplier?: number;
}

export const SAMPLE_BATCH_CSV = [
  "transaction_id,tx_amount,tx_hour,account_age_days,velocity_1h,velocity_24h,avg_amount_30d,amount_vs_avg_ratio,shipping_billing_mismatch,device_reuse_count,is_digital_goods,prior_chargebacks,country_risk_score,estimated_margin,estimated_ltv_loss,shipping_cost",
  "CSV-SAFE-001,48.50,14,540,0,1,52.00,0.93,0,0,0,0,0.06,16.50,135.00,6.16",
  "CSV-REVIEW-002,146.06,2,195,2,4,112.00,1.30,1,2,0,0,0.32,54.32,185.00,8.60",
  "CSV-BLOCK-003,176.97,3,8,4,5,65.00,2.72,1,4,0,1,0.48,58.11,65.00,9.37",
].join("\n");

export function parseCsvLine(line: string): string[] {
  const fields: string[] = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < line.length && line[i + 1] === '"') {
          current += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      fields.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  fields.push(current.trim());
  return fields;
}

function detectLeakageHeaders(headers: string[]): string[] {
  const leaks: string[] = [];
  for (const h of headers) {
    const lower = h.trim().toLowerCase();
    if (ALLOWED_COLUMNS.has(lower)) {
      continue;
    }
    if (FORBIDDEN_LEAKAGE_SUBSTRINGS.some((token) => lower.includes(token))) {
      leaks.push(h);
    }
  }
  return leaks.sort();
}

function parseNumberCell(
  raw: string,
  col: string,
  rowNum: number,
  minVal: number,
  maxVal?: number
): number {
  const val = Number(raw);
  if (raw === "" || !Number.isFinite(val)) {
    throw new Error(`Row ${rowNum}: column "${col}" must be a finite number (got "${raw}").`);
  }
  if (val < minVal) {
    throw new Error(`Row ${rowNum}: column "${col}" must be >= ${minVal} (got ${val}).`);
  }
  if (maxVal !== undefined && val > maxVal) {
    throw new Error(`Row ${rowNum}: column "${col}" must be <= ${maxVal} (got ${val}).`);
  }
  return val;
}

function parseBinaryCell(raw: string, col: string, rowNum: number): 0 | 1 {
  const val = parseNumberCell(raw, col, rowNum, 0, 1);
  if (val !== 0 && val !== 1) {
    throw new Error(`Row ${rowNum}: column "${col}" must be 0 or 1 (got ${val}).`);
  }
  return val === 1 ? 1 : 0;
}

export function parseBatchCsv(
  csvText: string,
  defaults?: BatchCostDefaults
): ScoreRequest[] {
  const rawLines = csvText
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (rawLines.length < 2) {
    throw new Error("CSV must include a header row and at least one transaction row.");
  }

  const headers = parseCsvLine(rawLines[0]).map((h) => h.trim());
  const leaks = detectLeakageHeaders(headers);
  if (leaks.length > 0) {
    throw new Error(
      `Post-authorization leakage columns rejected in CSV: ${leaks.join(", ")}`
    );
  }

  const headerIndex = new Map<string, number>();
  headers.forEach((h, idx) => {
    headerIndex.set(h, idx);
  });

  const missing = REQUIRED_BATCH_CSV_COLUMNS.filter((col) => !headerIndex.has(col));
  if (missing.length > 0) {
    throw new Error(`CSV is missing required pre-auth columns: ${missing.join(", ")}`);
  }

  const dataLines = rawLines.slice(1);
  if (dataLines.length > MAX_BATCH_CSV_ROWS) {
    throw new Error(
      `Batch preview supports at most ${MAX_BATCH_CSV_ROWS} rows (received ${dataLines.length}).`
    );
  }

  const rows: ScoreRequest[] = [];
  for (let i = 0; i < dataLines.length; i += 1) {
    const rowNum = i + 2;
    const cells = parseCsvLine(dataLines[i]);
    if (cells.length !== headers.length) {
      throw new Error(
        `Row ${rowNum}: expected ${headers.length} columns but found ${cells.length}.`
      );
    }

    const cell = (col: string): string => {
      const idx = headerIndex.get(col);
      return idx === undefined ? "" : cells[idx] ?? "";
    };

    const rawTxId = cell("transaction_id");
    const txId = rawTxId || `CSV-ROW-${String(i + 1).padStart(3, "0")}`;

    const rawHour = parseNumberCell(cell("tx_hour"), "tx_hour", rowNum, 0, 23);
    if (!Number.isInteger(rawHour)) {
      throw new Error(`Row ${rowNum}: column "tx_hour" must be an integer in [0, 23].`);
    }

    const rawShipping = cell("shipping_cost");
    const shippingCost =
      rawShipping === ""
        ? 0
        : parseNumberCell(rawShipping, "shipping_cost", rowNum, 0);

    const optOverride = (
      col: keyof BatchCostDefaults,
      minVal: number,
      maxVal?: number,
      strictGreaterThanMin = false
    ): number | undefined => {
      const raw = cell(col);
      if (raw !== "") {
        const parsed = parseNumberCell(raw, col, rowNum, minVal, maxVal);
        if (strictGreaterThanMin && parsed <= minVal) {
          throw new Error(
            `Row ${rowNum}: column "${col}" must be > ${minVal} (got ${parsed}).`
          );
        }
        return parsed;
      }
      return defaults?.[col];
    };

    const req: ScoreRequest = {
      transaction_id: txId,
      tx_amount: parseNumberCell(cell("tx_amount"), "tx_amount", rowNum, 0),
      tx_hour: rawHour,
      account_age_days: parseNumberCell(
        cell("account_age_days"),
        "account_age_days",
        rowNum,
        0
      ),
      velocity_1h: parseNumberCell(cell("velocity_1h"), "velocity_1h", rowNum, 0),
      velocity_24h: parseNumberCell(cell("velocity_24h"), "velocity_24h", rowNum, 0),
      avg_amount_30d: parseNumberCell(cell("avg_amount_30d"), "avg_amount_30d", rowNum, 0),
      amount_vs_avg_ratio: parseNumberCell(
        cell("amount_vs_avg_ratio"),
        "amount_vs_avg_ratio",
        rowNum,
        0
      ),
      shipping_billing_mismatch: parseBinaryCell(
        cell("shipping_billing_mismatch"),
        "shipping_billing_mismatch",
        rowNum
      ),
      device_reuse_count: parseNumberCell(
        cell("device_reuse_count"),
        "device_reuse_count",
        rowNum,
        0
      ),
      is_digital_goods: parseBinaryCell(
        cell("is_digital_goods"),
        "is_digital_goods",
        rowNum
      ),
      prior_chargebacks: parseNumberCell(
        cell("prior_chargebacks"),
        "prior_chargebacks",
        rowNum,
        0
      ),
      country_risk_score: parseNumberCell(
        cell("country_risk_score"),
        "country_risk_score",
        rowNum,
        0,
        1
      ),
      estimated_margin: parseNumberCell(
        cell("estimated_margin"),
        "estimated_margin",
        rowNum,
        0
      ),
      estimated_ltv_loss: parseNumberCell(
        cell("estimated_ltv_loss"),
        "estimated_ltv_loss",
        rowNum,
        0
      ),
      shipping_cost: shippingCost,
    };

    const cbFee = optOverride("chargeback_fee", 0);
    const revCost = optOverride("review_cost", 0);
    const revAcc = optOverride("review_accuracy", 0.5, 1, true);
    const ltvMult = optOverride("ltv_loss_multiplier", 0);

    if (cbFee !== undefined) req.chargeback_fee = cbFee;
    if (revCost !== undefined) req.review_cost = revCost;
    if (revAcc !== undefined) req.review_accuracy = revAcc;
    if (ltvMult !== undefined) req.ltv_loss_multiplier = ltvMult;

    rows.push(req);
  }

  return rows;
}
