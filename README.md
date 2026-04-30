# Biometria P2 - rozpoznawanie teczowki

Projekt rozwija `p1` i realizuje pipeline rozpoznawania czlowieka na podstawie obrazu teczowki:

- segmentacja zrenicy,
- estymacja granicy teczowki,
- rozwiniecie teczowki do prostokata,
- podzial na 8 pasow radialnych,
- kodowanie sygnalu falka Gabora,
- porownanie kodow odlegloscia Hamminga.

## Uruchomienie

```bash
pip install -r requirements.txt
python app.py
```
