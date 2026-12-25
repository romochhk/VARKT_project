import csv
from datetime import datetime
import time
import sys
sys.path.append("/Users/admin/Library/Python/3.13/lib/python/site-packages")

import krpc


def create_body_streams(conn, vessel):
    body = vessel.orbit.body
    surface_flight = vessel.flight(body.reference_frame)
    orbital_flight = vessel.flight(body.non_rotating_reference_frame)
    return {
        'body_name': body.name,
        'altitude': conn.add_stream(getattr, surface_flight, 'mean_altitude'),
        'surface_speed': conn.add_stream(getattr, surface_flight, 'speed'),
        'orbital_speed': conn.add_stream(getattr, orbital_flight, 'speed'),
    }


def main():
    conn = krpc.connect(name='Apollo 8 Telemetry Logger')
    space_center = conn.space_center
    vessel = space_center.active_vessel

    ut = conn.add_stream(getattr, space_center, 'ut')
    met = conn.add_stream(getattr, vessel, 'met')
    mass = conn.add_stream(getattr, vessel, 'mass')
    streams = create_body_streams(conn, vessel)

    filename = f"ksp_telemetry_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    try:
        with open(filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'ut_s',
                'met_s',
                'body',
                'altitude_m',
                'mass_kg',
                'surface_speed_ms',
                'orbital_speed_ms',
            ])
            print(f'Запись телеметрии в {filename}. Нажмите Ctrl+C для остановки.')

            while True:
                current_body = vessel.orbit.body.name
                if current_body != streams['body_name']:
                    for key in ('altitude', 'surface_speed', 'orbital_speed'):
                        streams[key].remove()
                    streams = create_body_streams(conn, vessel)

                row = [
                    round(ut(), 2),
                    round(met(), 2),
                    current_body,
                    round(streams['altitude'](), 2),
                    round(mass(), 2),
                    round(streams['surface_speed'](), 2),
                    round(streams['orbital_speed'](), 2),
                ]
                writer.writerow(row)
                f.flush()
                time.sleep(0.5)
    except KeyboardInterrupt:
        print(f'\nЗапись остановлена. Файл сохранен: {filename}')
    finally:
        conn.close()


if __name__ == '__main__':
    main()
