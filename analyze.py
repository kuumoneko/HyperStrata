t = open(r'engine/cmake/strata_poly.cmake', 'rb').read()
print(f'Driver refs: {t.count(b"_strata_poly_driver")}')
print(f'Lines: {t.count(b"\r\n")} + 1')
