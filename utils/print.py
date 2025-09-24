"""
print.py
--------

Custom progress logging and ASCII art display utilities for the pipeline.

Features
--------
- `setup_progress_bar` : global tqdm setup used by main scripts
- `log_step`           : prints step titles as centered colored banners
- `print_ascii`        : prints fun DNA double helix animation (ASCII art)

Dependencies
------------
- tqdm
"""

from tqdm import tqdm

# Global shared objects (used in main pipeline script)
current_step = [0]
total_steps = [0]
progress_bar = [None]

def setup_progress_bar(steps: list[str], verbose: bool):
    """
    Initialize a tqdm progress bar based on the number of steps.

    Parameters
    ----------
    steps : list of str
        List of steps to display in the bar.
    verbose : bool
        If False, disables the bar (silent mode).
    """
    total_steps[0] = len(steps)
    current_step[0] = 0
    progress_bar[0] = tqdm(
        total=total_steps[0],
        disable=not verbose,
        bar_format="{desc} {bar} {percentage:3.0f}%",
        ncols=70
    )

def log_step(step_name: str):
    """
    Print a banner-style log message to mark the beginning of a step.

    Parameters
    ----------
    step_name : str
        Name of the processing step to highlight.
    """
    total_width = 93
    title = f" {step_name} "
    side_len = (total_width - len(title)) // 2
    line = "─" * side_len + title + "─" * (total_width - side_len - len(title))
    COLOR = '\033[94m'
    RESET = '\033[0m'
    print(f"\n{COLOR}[INFO] {line}{RESET}\n")

def print_ascii(ncol=100, nhelix=6, margin=5):
    """
    Display an animated DNA-like ASCII helix across the terminal.

    Parameters
    ----------
    ncol : int, default 100
        Width of the terminal display (number of characters).
    nhelix : int, default 6
        Number of helix instances to print horizontally.
    margin : int, default 5
        Number of empty columns left/right of the helix area.
    """
    # Séquences des étapes de l'hélice
    shapes = [
        "O---o",
        " O-o",
        "  O",
        " o-O",
        "o---O",
    ]
    # Largeur maximale d'une cellule
    width = max(len(s) for s in shapes)
    # Répéter la séquence 3 fois pour obtenir 15 lignes
    pattern = shapes * 3

    # Calcul des positions de départ pour chaque hélice
    # On espace uniformément entre margin et ncol-margin-width
    available = ncol - 2 * margin - width
    positions = [
        margin + int(round(i * available / (nhelix - 1)))
        for i in range(nhelix)
    ]

    for s in pattern:
        # Ajuster la cellule à la largeur fixe
        cell = s.ljust(width)
        # Créer une ligne vide de ncol espaces
        line = [' '] * ncol
        # Placer chaque hélice à la bonne position
        for pos in positions:
            for idx, ch in enumerate(cell):
                if 0 <= pos + idx < ncol:
                    line[pos + idx] = ch
        # Afficher la ligne complète
        print(''.join(line))

    print("\n")
    print("                 _______             _        ____            _       _____ _______ ")
    print("                |__   __|           | |      |  _ \          (_)     |  __ \__   __|")
    print("                   | |_ __ __ _  ___| |_ ___ | |_) |_ __ __ _ _ _ __ | |__) | | |   ")
    print("                   | | '__/ _` |/ __| __/ _ \|  _ <| '__/ _` | | '_ \|  _  /  | |  ")
    print("                   | | | | (_| | (__| || (_) | |_) | | | (_| | | | | | | \ \  | |   ")
    print("                   |_|_|  \__,_|\___|\__\___/|____/|_|  \__,_|_|_| |_|_|  \_\ |_| ")

    print("\n")
    print("                                            _           ")
    print("                                           | |          ")
    print("                                           | |__  _   _ ")
    print("                                           | '_ \| | | |")
    print("                                           | |_) | |_| |")
    print("                                           |_.__/ \__, |")
    print("                                                   __/ |")
    print("                                                  |___/ ")

    print("\n")
    print("             _____            _____             _     _        ____             _        _ ")
    print("            |  __ \          / ____|           | |   (_)      |  _ \           | |      | |")
    print("            | |  | |_ _     | (___   ___  _ __ | |__  _  ___  | |_) | ___   ___| | _____| |")
    print("            | |  | | '__|    \___ \ / _ \| '_ \| '_ \| |/ _ \ |  _ < / _ \ / __| |/ / _ \ |")
    print("            | |__| | |_      ____) | (_) | |_) | | | | |  __/ | |_) | (_) | (__|   <  __/ |")
    print("            |_____/|_(_)    |_____/ \___/| .__/|_| |_|_|\___| |____/ \___/ \___|_|\_\___|_|")
    print("                                        | |                                               ")
    print("                                        |_| ")

    print("\n")
    print("                 _____           _                    _____                           ")
    print("                / ____|         | |                  |  __ \                          ")
    print("               | |  __ _   _ ___| |_ __ ___   _____  | |__) |___  _   _ ___ ___ _   _ ")
    print("               | | |_ | | | / __| __/ _` \ \ / / _ \ |  _  // _ \| | | / __/ __| | | |")
    print("               | |__| | |_| \__ \ || (_| |\ V /  __/ | | \ \ (_) | |_| \__ \__ \ |_| |")
    print("                \_____|\__,_|___/\__\__,_| \_/ \___| |_|  \_\___/ \__,_|___/___/\__, |")
    print("                                                                                 __/ |")
    print("                                                                                |___/ ")
