import sys
import time

import httpx


URL = "http://localhost:8000/health"


def main() -> None:
    was_ok = True
    print(f"Supervision de {URL} toutes les 10 secondes (Ctrl+C pour arrêter)")
    while True:
        try:
            response = httpx.get(URL, timeout=3)
            if response.status_code == 200:
                if not was_ok:
                    print("OK: le service est retabli.")
                    was_ok = True
                else:
                    print("OK")
            else:
                print(f"ALERTE: code HTTP inattendu {response.status_code}")
                was_ok = False
        except httpx.RequestError as exc:
            print(f"ALERTE: API indisponible ({exc})")
            was_ok = False
        time.sleep(10)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSupervision arretee.")
