# MG5_aMC comparison of App. A

The paper compares the generator with MadGraph5_aMC@NLO on 20 000 events of the fixed-energy sample. The archived result is
`crosscheck/data/mg5_compare.npz`. To redo the comparison you need MG5_aMC 3.5.6, gfortran and the fixed-energy sample at
`crosscheck/data/events.npz` (see the README of the record).

1. Generate the standalone process `g g > g g g g` in this folder:

   ```console
   cd mg5
   mg5_aMC gg_4g_standalone.mg5        # writes gg_4g_sa/
   ```

2. Build the process with MG5's own makefile, so that `gg_4g_sa/lib/libdhelas.a` and `gg_4g_sa/lib/libmodel.a` exist:

   ```console
   make -C gg_4g_sa/SubProcesses/P1_gg_gggg
   ```

3. Add the two drivers and the copy of `matrix.f` that exports the color-flow amplitudes (JAMP) and the color matrix through
   a COMMON block (`matrix_jamp.patch` adds nine lines):

   ```console
   P=gg_4g_sa/SubProcesses/P1_gg_gggg
   cp drivers/dump_me.f drivers/dump_jamps.f $P/
   cp $P/matrix.f $P/matrix_jamp.f
   patch $P/matrix_jamp.f drivers/matrix_jamp.patch
   ./build_me.sh $P
   ./build_dump.sh $P
   ```

   The two build scripts set the macOS deployment target and SDK path for Homebrew's gfortran; on Linux remove those two
   lines.

4. Run the comparison from the top folder:

   ```console
   cd ..
   python -m crosscheck.run_mg5 --n 20000 --n-jamp 20
   ```

   It writes `crosscheck/data/mg5_compare.npz`: |M|² and the color-diagonal sums for all 64 helicities on the first 20 000
   events (driver `dump_me`) and the 120 color-flow amplitudes for all helicities on the first 20 events (driver
   `dump_jamps`).
