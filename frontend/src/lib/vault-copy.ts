// The browser's locked copy of the data key: the ONE thing this product stores in
// the browser (D8).
//
// One database, one record, 61 bytes of ciphertext. The piece that opens it is on
// the session's row at the server, so after a sign-out, an expired or ended session
// or a password change it is worth nothing. Never store anything else here, and never
// open IndexedDB anywhere else: ESLint and `tests/security/storage-discipline.test.ts`
// allow this file alone.
//
// A browser may refuse to store (private windows, a policy). Then the vault stays
// open in this tab only and a reload asks for the password, so no function rejects.

const DATABASE = "sec-gs-vault";
const STORE = "locked-data-key";
const RECORD = "current";

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore(STORE);
    };
    request.onsuccess = () => {
      resolve(request.result);
    };
    request.onerror = () => {
      reject(new Error("The browser database cannot be opened."));
    };
  });
}

async function run<T>(
  mode: IDBTransactionMode,
  action: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T | null> {
  try {
    const database = await openDatabase();
    try {
      return await new Promise<T>((resolve, reject) => {
        const transaction = database.transaction(STORE, mode);
        const request = action(transaction.objectStore(STORE));
        // `complete`, not the request's success: only then is it on disk.
        transaction.oncomplete = () => {
          resolve(request.result);
        };
        transaction.onabort = () => {
          reject(new Error("The browser database refused."));
        };
      });
    } finally {
      database.close();
    }
  } catch {
    return null;
  }
}

export async function saveCopy(copy: Uint8Array): Promise<void> {
  await run("readwrite", (store) => store.put(copy, RECORD));
}

export async function readCopy(): Promise<Uint8Array | null> {
  const copy = await run<unknown>("readonly", (store) => store.get(RECORD));
  return copy instanceof Uint8Array ? copy : null;
}

export async function deleteCopy(): Promise<void> {
  await run("readwrite", (store) => store.delete(RECORD));
}
