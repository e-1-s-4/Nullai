function isPrivateIpv4Octets(a: number, b: number, c: number, d: number): boolean {
  if (
    Number.isNaN(a) ||
    Number.isNaN(b) ||
    Number.isNaN(c) ||
    Number.isNaN(d) ||
    a > 255 ||
    b > 255 ||
    c > 255 ||
    d > 255
  ) {
    return true;
  }
  return (
    a === 0 ||
    a === 10 ||
    a === 127 ||
    (a === 100 && b >= 64 && b <= 127) ||
    (a === 169 && b === 254) ||
    (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 168) ||
    (a === 192 && b === 0 && (c === 0 || c === 2)) ||
    (a === 198 && (b === 18 || b === 19)) ||
    a >= 224
  );
}

export function isDisallowedHost(hostname: string): boolean {
  const lower = hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (!lower) return true;
  if (
    lower === 'localhost' ||
    lower.endsWith('.localhost') ||
    lower.endsWith('.local') ||
    lower.endsWith('.internal') ||
    lower === '::1' ||
    lower === '::' ||
    lower === '0:0:0:0:0:0:0:1' ||
    lower === '0:0:0:0:0:0:0:0' ||
    lower === '0.0.0.0' ||
    lower.startsWith('fe80:') ||
    lower.startsWith('fc') ||
    lower.startsWith('fd') ||
    lower.startsWith('ff')
  ) {
    return true;
  }

  // Dotted IPv4-mapped IPv6 (e.g. ::ffff:127.0.0.1)
  if (lower.startsWith('::ffff:')) {
    const rest = lower.slice('::ffff:'.length);
    const mappedDot = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(rest);
    if (mappedDot) {
      return isPrivateIpv4Octets(
        Number(mappedDot[1]),
        Number(mappedDot[2]),
        Number(mappedDot[3]),
        Number(mappedDot[4])
      );
    }
    // Hex IPv4-mapped IPv6 (e.g. ::ffff:7f00:1)
    const mappedHex = /^([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(rest);
    if (mappedHex) {
      const hi = parseInt(mappedHex[1], 16);
      const lo = parseInt(mappedHex[2], 16);
      return isPrivateIpv4Octets((hi >> 8) & 0xff, hi & 0xff, (lo >> 8) & 0xff, lo & 0xff);
    }
  }

  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(lower);
  if (ipv4) {
    return isPrivateIpv4Octets(
      Number(ipv4[1]),
      Number(ipv4[2]),
      Number(ipv4[3]),
      Number(ipv4[4])
    );
  }
  // Reject raw integer/hex IP tricks (e.g. http://2130706433)
  if (/^\d+$/.test(lower) || /^0x[0-9a-f]+$/i.test(lower)) {
    return true;
  }
  return false;
}

export function isReadableContentType(contentType: string | null): boolean {
  if (!contentType) return true;
  const mime = contentType.split(';')[0].trim().toLowerCase();
  if (!mime) return true;
  return (
    mime.startsWith('text/') ||
    mime === 'application/json' ||
    mime === 'application/xml' ||
    mime === 'application/xhtml+xml' ||
    mime.endsWith('+json') ||
    mime.endsWith('+xml')
  );
}
