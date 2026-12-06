// The key that tells the same file dropped twice. On plain http over the LAN (the phone via the QR address) the
// browser has no crypto.subtle, so the name, size and date stand in for the hash (DK code check B).
export async function dropKey(file: Blob & { name: string; lastModified: number }, subtle: SubtleCrypto | null | undefined = globalThis.crypto?.subtle): Promise<string> {
  if (!subtle) return `${file.name}:${file.size}:${file.lastModified}`;
  const hash = await subtle.digest("SHA-256", await file.arrayBuffer());
  return Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("");
}
