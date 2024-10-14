# main.py

import sys
from models import model1, model2

def main():
    if len(sys.argv) > 1:
        if sys.argv[1] == 'model1':
            print("Running Model 1: Current Codebase Analysis")
            model1.run_model1()
        elif sys.argv[1] == 'model2':
            months = int(sys.argv[2]) if len(sys.argv) > 2 else None
            print(f"Running Model 2: Pull Request Analysis Over {months or 'Default'} Months")
            model2.run_model2(months)
        elif sys.argv[1] == 'both':
            months = int(sys.argv[2]) if len(sys.argv) > 2 else None
            print("Running both Model 1 and Model 2")
            print("\nStarting Model 1:")
            model1.run_model1()
            print(f"\nStarting Model 2 with {months or 'Default'} months:")
            model2.run_model2(months)
        else:
            print("Invalid argument. Use 'model1', 'model2', or 'both'.")
    else:
        print("Running both Model 1 and Model 2 with default parameters")
        print("\nStarting Model 1:")
        model1.run_model1()
        print("\nStarting Model 2:")
        model2.run_model2()

if __name__ == '__main__':
    main()
