"""
Validation package - the third Polytrack UI step (Setup -> Processing ->
Validation). Vendored from the sibling Polytrack_Annotator repo so
reviewing tracked output, evaluating track-level signals against human
labels, and tuning config from that evaluation all live in one app.

Module dependency boundary (deliberate, see each module's docstring):
  configpath / discovery / scoring / evaluate / feedback  -> stdlib only
  tracks                                                   -> + pandas, cv2
  video / screen                                           -> + PySide6

src/polytrack/main.py and tools/evaluate_annotations.py must be able to import the
stdlib-only modules without pulling in Qt or pandas.
"""
