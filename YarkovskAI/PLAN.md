# YarkovskAI: emulator nelinearnog Yarkovsky drifta za NEA (glavna osa rotacije)

Stanje 2026-12-23. Do sada je samo dogovaran plan: nema STL elipsoida, skripti ni runova.
Nastavak na serveru: "Procitaj YarkovskAI/PLAN.md i nastavi od koraka 1."

## Cilj
- Meta: NEA (odluka korisnika). Rotacija oko glavne ose, bez tumblinga.
- Fokus na onome sto linearni model ne pokriva, a numericki trazi duge runove. Korisnik predlaze oblik i
  ekscentricnost; nelinearnost T^4 je takodje kljucna (predlog, korisnik ga jos nije potvrdio).
- Radna formulacija: nelinearni Yarkovsky za troosne elipsoide na ekscentricnim orbitama;
  emulator uci korekciju (razliku, ne kolicnik) u odnosu na linearnu teoriju.

## Parametri
Konveksan elipsoid (bez senki i samozagrevanja), 1D provodjenje:

    da/dt = (1-A) S(a) / (c rho D n) * f(a/c, b/c, gamma, lambda_L, e, Theta, N)
    Theta = Gamma sqrt(omega) / (eps sigma T*^3),   N = P_orb / P_rot

- S(a) = solarni fluks na rastojanju a, eps sigma T*^4 = (1-A) S(a), D = zapreminski ekvivalentan precnik.
- A, eps, rho, D se ne uzorkuju; TI, P i a ulaze kroz Theta i N. IZVEDENO, NIJE JOS PROVERENO runovima
  (osim 1/D skaliranja, koje jeste).
- lambda_L je potreban za e > 0; za elipsoid simetrija lambda_L -> lambda_L + 180 deg, dovoljno 0-180.
- f moze biti oba znaka: ne koristiti log.

## Sta znamo (sfera, puni model prema linearnom)
- e = 0.5, a = 1 au: gamma 0: +4..-4 %; gamma 60: +2..-9 %; gamma ~90: +14..+40 %.
- Slicno je i za e = 0, pa e do ~0.5 samo po sebi malo kvari linearnu teoriju. e = 0.6-0.9 nije ispitano.
- Efekat oblika nije izolovan. Sfera sa 80 faceta ima gresku ~1.6 %.
- Linearna teorija postoji i za sferoide (Vokrouhlicky 1998).

## Koraci
1. Elipsoidni STL (a >= b >= c, rotacija oko c = z, ista zapremina), skripta i CSV. `run_batch.py` iz
   results/apophis_flyby_2029 treba da cita i putanju do STL-a iz CSV-a; najduzi runovi prvi.
2. Provera skaliranja: razliciti A, TI, P, a uz isto Theta i N moraju dati isto f.
3. Konvergencija po facetama, koraku i dubini na ekstremima (narocito e = 0.8 i mali TI).
4. Pilot (~300 runova, moze 1000-2000):
   (a/c, b/c) = (1,1), (1.5,1.5), (1.5,1), (2.5,1.5); e = 0, 0.3, 0.6, 0.8; gamma = 0, 45, 90, 135;
   lambda_L = 0, 90 gde je bitno; tri Theta (TI ~100-1000); N ~ 300 plus nekoliko vecih N.
   Pitanja: (a) da li je f ~ f_sfera * g(oblik)? Ako jeste, ML za oblik nije potreban.
            (b) da li f prilazi granici za veliko N? To odredjuje cenu glavnog skupa.
5. Glavni skup (Sobol, nekoliko hiljada, nezavisan test skup); GP ili ansambl malih mreza.
6. Greska elipsoidne aproksimacije na stvarnim oblicima (Apophis i jos nekoliko).

## Podesavanja
- temp_solver: tempestovsky_implicit; layer_grid: geometric, ratio 1.05; E_ratio 1, I1 = I2 = 0.5, P = 2 * P_phi_h.
- yarkovsky_tolerance 1e-3 (0.005 u run_batch.py je zbog tumblinga). gamma = 90 - beta_L.
- Sve u orbitalnom sistemu asteroida (x ka perihelu), nikad ekliptika.
- Memorija: max_insolation_memory_mb podrazumevano 500 po procesu (128 procesa ~64 GB plus ostalo).
- Linearna osnova: "Vokrouhlicky model/linearni_model_eccentric.py", yarko_eccentric sa pole_longitude.

## Cena (procena iz Apophis batch-a: ~300 s po runu na jednom jezgru za N ~ 280, raste ~ sa N)
128 jezgara: pilot 15-30 min; 5000 runova: N 2000 ~1 dan, N 4000 ~2 dana, N 20000 ~10 dana.

## Otvoreno
- RAM servera, SLURM ili direktna prijava, 128 fizickih jezgara ili hyperthreading (lscpu).
- Konacni opsezi za e, N, Theta i oblik.
