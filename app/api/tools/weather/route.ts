import { NextResponse } from 'next/server';

const WMO_CODES: Record<number, string> = {
  0: 'Clear sky',
  1: 'Mainly clear',
  2: 'Partly cloudy',
  3: 'Overcast',
  45: 'Fog',
  48: 'Depositing rime fog',
  51: 'Light drizzle',
  53: 'Moderate drizzle',
  55: 'Dense drizzle',
  61: 'Slight rain',
  63: 'Moderate rain',
  65: 'Heavy rain',
  71: 'Slight snow',
  73: 'Moderate snow',
  75: 'Heavy snow',
  80: 'Slight rain showers',
  81: 'Moderate rain showers',
  82: 'Violent rain showers',
  95: 'Thunderstorm',
};

export async function POST(req: Request) {
  try {
    const body = (await req.json()) as { location?: unknown };
    const location = typeof body.location === 'string' ? body.location.trim() : '';
    if (!location) {
      return NextResponse.json({ result: 'Error: missing location' });
    }

    // Try Open-Meteo geocoding + forecast first (fast, keyless JSON)
    try {
      const geoResp = await fetch(
        `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(
          location
        )}&count=1&language=en&format=json`,
        { signal: AbortSignal.timeout(8_000) }
      );
      if (geoResp.ok) {
        const geo = (await geoResp.json()) as {
          results?: Array<{
            name: string;
            country?: string;
            admin1?: string;
            latitude: number;
            longitude: number;
          }>;
        };
        const hit = geo.results?.[0];
        if (hit) {
          const fcResp = await fetch(
            `https://api.open-meteo.com/v1/forecast?latitude=${hit.latitude}&longitude=${hit.longitude}&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code&daily=temperature_2m_min,temperature_2m_max,weather_code&timezone=auto&forecast_days=3`,
            { signal: AbortSignal.timeout(8_000) }
          );
          if (fcResp.ok) {
            const fc = (await fcResp.json()) as {
              current?: {
                temperature_2m: number;
                apparent_temperature: number;
                relative_humidity_2m: number;
                wind_speed_10m: number;
                weather_code: number;
              };
              daily?: {
                time: string[];
                temperature_2m_min: number[];
                temperature_2m_max: number[];
                weather_code: number[];
              };
            };
            const cur = fc.current;
            if (cur) {
              const place = [hit.name, hit.admin1, hit.country].filter(Boolean).join(', ');
              const days = (fc.daily?.time ?? []).slice(0, 3).map((d, i) => ({
                date: d,
                min_c: String(Math.round(fc.daily?.temperature_2m_min[i] ?? 0)),
                max_c: String(Math.round(fc.daily?.temperature_2m_max[i] ?? 0)),
                conditions: WMO_CODES[fc.daily?.weather_code[i] ?? 0] ?? 'Unknown',
              }));
              return NextResponse.json({
                result: JSON.stringify({
                  location: place || location,
                  temperature_c: String(Math.round(cur.temperature_2m)),
                  feels_like_c: String(Math.round(cur.apparent_temperature)),
                  conditions: WMO_CODES[cur.weather_code] ?? 'Unknown',
                  humidity: String(Math.round(cur.relative_humidity_2m)),
                  wind_kmph: String(Math.round(cur.wind_speed_10m)),
                  forecast: days,
                }),
              });
            }
          }
        }
      }
    } catch {
      // fall through to wttr.in
    }

    // Fallback to wttr.in JSON
    const wttrResp = await fetch(
      `https://wttr.in/${encodeURIComponent(location)}?format=j1`,
      {
        headers: { 'User-Agent': 'NullAI/1.0' },
        signal: AbortSignal.timeout(8_000),
      }
    );
    if (!wttrResp.ok) {
      return NextResponse.json({
        result: `Error: no weather for '${location}' (HTTP ${wttrResp.status})`,
      });
    }
    const d = (await wttrResp.json()) as {
      current_condition?: Array<{
        temp_C: string;
        FeelsLikeC: string;
        humidity: string;
        windspeedKmph: string;
        weatherDesc: Array<{ value: string }>;
      }>;
      nearest_area?: Array<{
        areaName?: Array<{ value: string }>;
        country?: Array<{ value: string }>;
      }>;
      weather?: Array<{
        date: string;
        mintempC: string;
        maxtempC: string;
        hourly: Array<{ weatherDesc: Array<{ value: string }> }>;
      }>;
    };
    const now = d.current_condition?.[0];
    if (!now) {
      return NextResponse.json({ result: `Error: no weather for '${location}'` });
    }
    const area = d.nearest_area?.[0];
    const place = [area?.areaName?.[0]?.value, area?.country?.[0]?.value]
      .filter(Boolean)
      .join(', ');
    const days = (d.weather ?? []).slice(0, 3).map((w) => ({
      date: w.date,
      min_c: w.mintempC,
      max_c: w.maxtempC,
      conditions: w.hourly?.[4]?.weatherDesc?.[0]?.value || w.hourly?.[0]?.weatherDesc?.[0]?.value || '',
    }));

    return NextResponse.json({
      result: JSON.stringify({
        location: place || location,
        temperature_c: now.temp_C,
        feels_like_c: now.FeelsLikeC,
        conditions: now.weatherDesc?.[0]?.value || '',
        humidity: now.humidity,
        wind_kmph: now.windspeedKmph,
        forecast: days,
      }),
    });
  } catch (err) {
    return NextResponse.json({
      result: `Error: no weather data (${err instanceof Error ? err.name : 'Error'})`,
    });
  }
}
