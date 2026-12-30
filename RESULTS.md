# Hasil awal (30 Desember 2026)

## Bahasa Indonesia
FLEURS test, Whisper large-v3-turbo (int8, CPU). 100 rekaman, 80 kalimat unik, 800 baris.
"Klaim" = angka dan negasi. Tingkat salah tanpa abstain: 12,5%.

| Gate (AURC, kecil = baik) | Kondisi dikenal | Kondisi baru |
|---|---|---|
| A: avg_logprob | 0,0323 | 0,0323 |
| B: fitur model | 0,0363 | 0,0358 |
| C: fitur model + sinyal | 0,0281 | 0,0529 |

CI95 selisih AURC C−B: dikenal [-0,0293; 0,0028], baru [-0,0169; 0,0410].

**Kesimpulan: manfaat fitur sinyal belum terbukti.**

Salah per kondisi: clean 2%, codec 2%, noise15 4%, reverb 5%, clip 7%, noise5 24%, noise0 51%.

## Bahasa Jawa (eksploratif)
Audio bersih, sampel kecil. Semua kalimat Jawa dinilai salah, baik dengan `small` maupun
`large-v3-turbo`. Penyebabnya campuran: salah dengar (mis. negasi "ora" hilang atau menjadi "orang")
dan parser angka Jawa yang belum lengkap. Belum dianotasi manual, jadi bukan angka tingkat kesalahan.
