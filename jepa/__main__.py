import sys

if __name__ == '__main__':
    if len(sys.argv) > 1:
        from jepa.cli import main
        sys.exit(main())
    from jepa.gui import main
    main()
