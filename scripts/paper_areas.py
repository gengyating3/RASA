"""Normalized areas and primary contrasts from the displayed means in Tables 2, 4 and 5."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]/'docs'/'budget_means.csv'
TASKS = ('mpqat','mpqap','mpqai','agnews','amzn')


def area(curve, lower):
    x = curve[lower//10-1:]
    return (2*sum(x)-x[0]-x[-1])/(2*(len(x)-1))


def display(value):
    return str((Decimal(value.numerator)/Decimal(value.denominator)).quantize(
        Decimal('0.01'), rounding=ROUND_HALF_UP))


def main():
    with SOURCE.open(encoding='utf-8-sig') as source:
        curves = {row['experiment']:[Fraction(row[str(x)]) for x in range(10,101,10)]
                  for row in csv.DictReader(source)}
    print('Experiment | K=10-100 | K=30-100 | K=40-100')
    for name,curve in curves.items():
        print(name,*(display(area(curve,k)) for k in (10,30,40)),sep=' | ')
    counts = [0,0,0]
    def gain(task,k):
        return area(curves['rasa_'+task],k)-area(curves['baseline_'+task],k)
    print('Task | wins / ties / losses | gain at K=40-100')
    for task in TASKS:
        d=[a-b for a,b in zip(curves['rasa_'+task][3:],curves['baseline_'+task][3:])]
        w=[sum(v>0 for v in d),d.count(0),sum(v<0 for v in d)]
        counts=[x+y for x,y in zip(counts,w)]
        print(task,'/'.join(map(str,w)),display(gain(task,40)),sep=' | ')
    print('Total','/'.join(map(str,counts)))
    for k in (40,30,10):
        print(f'Mean gain {k}-100',display(sum(gain(t,k) for t in TASKS)/len(TASKS)))
    for tasks in (TASKS[:2]+TASKS[3:],TASKS[3:]):
        print(', '.join(tasks),display(sum(gain(t,40) for t in tasks)/len(tasks)))

if __name__=='__main__':
    main()
