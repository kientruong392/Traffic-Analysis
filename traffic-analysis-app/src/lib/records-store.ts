import { MAX_RECORDS, type RunRecord } from "@/lib/traffic";

const STORAGE_KEY = "traffic-vision-run-records-v1";
const EMPTY_RECORDS: RunRecord[] = [];

const listeners = new Set<() => void>();
let cachedRaw: string | null | undefined;
let cachedRecords: RunRecord[] = EMPTY_RECORDS;

function notify() {
  for (const listener of listeners) listener();
}

export function subscribeRecords(listener: () => void) {
  listeners.add(listener);
  if (typeof window === "undefined") {
    return () => {
      listeners.delete(listener);
    };
  }
  const onStorage = (event: StorageEvent) => {
    if (event.key === STORAGE_KEY) {
      cachedRaw = undefined;
      notify();
    }
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

export function getRecordsSnapshot(): RunRecord[] {
  if (typeof window === "undefined") return EMPTY_RECORDS;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === cachedRaw) return cachedRecords;
    cachedRaw = raw;
    if (!raw) {
      cachedRecords = EMPTY_RECORDS;
      return cachedRecords;
    }
    const parsed = JSON.parse(raw) as RunRecord[];
    cachedRecords = Array.isArray(parsed)
      ? parsed.slice(-MAX_RECORDS)
      : EMPTY_RECORDS;
    return cachedRecords;
  } catch {
    return EMPTY_RECORDS;
  }
}

export function getServerRecordsSnapshot(): RunRecord[] {
  return EMPTY_RECORDS;
}

export function appendRunRecord(record: Omit<RunRecord, "id" | "runNumber">) {
  const current = getRecordsSnapshot();
  const nextNumber =
    current.reduce((max, item) => Math.max(max, item.runNumber || 0), 0) + 1;
  const fullRecord: RunRecord = {
    ...record,
    id: `${Date.now()}-${nextNumber}`,
    runNumber: nextNumber,
  };
  // Quy tắc FIFO: tối đa 10 record, vượt quá thì xóa record đầu tiên.
  const next = [...current, fullRecord];
  const trimmed =
    next.length > MAX_RECORDS ? next.slice(next.length - MAX_RECORDS) : next;
  const raw = JSON.stringify(trimmed);
  cachedRaw = raw;
  cachedRecords = trimmed;
  try {
    window.localStorage.setItem(STORAGE_KEY, raw);
  } catch {
    // Nếu localStorage bị chặn vẫn giữ bản ghi tạm trên RAM (cachedRecords).
  }
  notify();
}

export function clearRunRecords() {
  cachedRaw = null;
  cachedRecords = EMPTY_RECORDS;
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Bỏ qua lỗi quyền truy cập storage.
  }
  notify();
}
