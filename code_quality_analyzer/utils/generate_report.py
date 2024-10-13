import json
import os
import logging

def generate_report(prioritized_issues):
    report_data = []
    for file_path, data in prioritized_issues:
        report_data.append({
            'file_path': file_path,
            'score': data['score'],
            'complexity': data['complexity'],
            'issues': data['issues'],
            'context': data['context']
        })
    report_dir = 'reports'
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, 'code_quality_report.json')
    with open(report_path, 'w') as report_file:
        json.dump(report_data, report_file, indent=4)
    logging.info("Report generated.")
    return report_path
