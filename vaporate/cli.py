"""CLI: python -m vaporate <команда>."""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="vaporate",
        description="Связка TAPSim + LAMMPS для полевого испарения "
                    "(реимплементация pyvaporate)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="запустить полный цикл по setup.yaml; "
                                       "прерванный прогон возобновляется сам")
    p_run.add_argument("config", help="путь к setup.yaml")
    p_run.add_argument("--restart", action="store_true",
                       help="игнорировать state.json и начать прогон заново")

    p_scale = sub.add_parser(
        "scale-emitter",
        help="одноразово отмасштабировать готовый node-файл "
             "(например, привести a=5.0 к физическому a=3.165: фактор 0.633)")
    p_scale.add_argument("input")
    p_scale.add_argument("output")
    p_scale.add_argument("factor", type=float)

    p_xyz = sub.add_parser("xyz",
                           help="выгрузить снапшоты атомов по шагам в .xyz "
                                "(OVITO/VMD)")
    p_xyz.add_argument("run_dir")
    p_xyz.add_argument("-o", "--output", default=None,
                       help="каталог для .xyz (по умолчанию run_dir/xyz)")

    p_sum = sub.add_parser("summary",
                           help="сводка прогона: CN, напряжение, классы, смещения")
    p_sum.add_argument("run_dir")
    p_sum.add_argument("-o", "--output", default="summary.png")

    p_org = sub.add_parser("origin-map",
                           help="откуда улетали атомы (цвет = номер шага)")
    p_org.add_argument("run_dir")
    p_org.add_argument("-o", "--output", default="origin_map.png")

    p_prof = sub.add_parser("profiles",
                            help="профили формы кончика по шагам")
    p_prof.add_argument("run_dir")
    p_prof.add_argument("-o", "--output", default="profiles.png")
    p_prof.add_argument("-n", "--curves", type=int, default=8)

    p_anim = sub.add_parser("animate",
                            help="анимации: детекторная карта и форма кончика")
    p_anim.add_argument("run_dir")
    p_anim.add_argument("--what", choices=["detector", "shape", "both"],
                        default="both")
    p_anim.add_argument("--every", type=int, default=4,
                        help="брать каждый N-й шаг")
    p_anim.add_argument("--fps", type=int, default=10)
    p_anim.add_argument("--frames", action="store_true",
                        help="дополнительно сохранить кадры в PNG")
    p_anim.add_argument("-o", "--outdir", default=None,
                        help="каталог для результатов (по умолчанию run_dir)")

    p_map = sub.add_parser("detector-map",
                           help="построить детекторную карту по прогону")
    p_map.add_argument("run_dir")
    p_map.add_argument("-o", "--output", default="detector_map.png")

    args = parser.parse_args(argv)

    if args.command == "run":
        from vaporate.config import load_config
        from vaporate.pipeline import Pipeline
        Pipeline(load_config(args.config)).run(restart=args.restart)
    elif args.command == "scale-emitter":
        from vaporate.builder import scale_node_file
        nf = scale_node_file(args.input, args.output, args.factor)
        print(f"OK: {nf.n_nodes} узлов, фактор {args.factor} -> {args.output}")
    elif args.command == "xyz":
        from vaporate.postprocess import export_xyz
        paths = export_xyz(args.run_dir, args.output)
        print(f"OK: {len(paths)} снапшотов -> {paths[0].rsplit('/', 1)[0]}")
    elif args.command in ("summary", "origin-map", "profiles"):
        from vaporate import visualize as V
        fn = {"summary": V.summary, "origin-map": V.origin_map,
              "profiles": V.profiles}[args.command]
        kw = {"n_curves": args.curves} if args.command == "profiles" else {}
        print("OK:", fn(args.run_dir, args.output, **kw))
    elif args.command == "animate":
        import os as _os
        from vaporate import visualize as V
        outdir = args.outdir or args.run_dir
        _os.makedirs(outdir, exist_ok=True)
        if args.what in ("detector", "both"):
            fd = _os.path.join(outdir, "frames_detector") if args.frames else None
            print("OK:", V.animate_detector(
                args.run_dir, _os.path.join(outdir, "detector.mp4"),
                every=args.every, fps=args.fps, frames_dir=fd))
        if args.what in ("shape", "both"):
            fd = _os.path.join(outdir, "frames_shape") if args.frames else None
            print("OK:", V.animate_shape(
                args.run_dir, _os.path.join(outdir, "shape.mp4"),
                every=args.every, fps=args.fps, frames_dir=fd))
    elif args.command == "detector-map":
        from vaporate.postprocess import detector_map
        out = detector_map(args.run_dir, args.output)
        print(f"OK: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
