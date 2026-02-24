import csv, datetime, sys
infile = r'G:\\Github\\proj\\Reviews.csv'
outfile = r'G:\\Github\\proj\\Reviews_cleaned.csv'
count = 0
try:
    with open(infile, newline='', encoding='utf-8') as fin, open(outfile, 'w', newline='', encoding='utf-8') as fout:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            print('No header found in input file', file=sys.stderr)
            sys.exit(1)
        fieldnames = list(reader.fieldnames) + ['ReviewDate','HelpfulnessRatio']
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        for row in reader:
            # convert Time to ISO date
            t = row.get('Time','')
            try:
                t_int = int(float(t))
                rd = datetime.datetime.utcfromtimestamp(t_int).isoformat()
            except Exception:
                rd = ''
            # compute HelpfulnessRatio
            try:
                num = int(row.get('HelpfulnessNumerator','0') or 0)
            except:
                num = 0
            try:
                den = int(row.get('HelpfulnessDenominator','0') or 0)
            except:
                den = 0
            hr = 0.0 if den == 0 else (num/den)
            row['ReviewDate'] = rd
            row['HelpfulnessRatio'] = ('{:.6f}'.format(hr))
            writer.writerow(row)
            count += 1
    print(f'Saved {outfile} with {count} rows')
except FileNotFoundError:
    print('Input file not found:', infile, file=sys.stderr)
    sys.exit(2)
except Exception as e:
    print('Error:', e, file=sys.stderr)
    sys.exit(3)
