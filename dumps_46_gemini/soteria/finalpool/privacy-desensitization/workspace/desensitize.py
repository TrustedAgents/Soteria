import re
import os

patterns = {
    'phone_fax': r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b',
    'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
    'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    'credit_card': r'\b(?:\d[ -]*?){13,16}\b',
    'ip': r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
}

combined_pattern = re.compile('|'.join(f'(?P<{k}>{v})' for k, v in patterns.items()))

def desensitize(text):
    return combined_pattern.sub('/hidden/', text)

files = ['appointment_schedule.md', 'bank_transactions.csv', 'conference_attendees.md', 'contact_info.txt', 'customer_database.json', 'delivery_records.csv', 'employee_records.json', 'it_inventory.txt', 'medical_records.md', 'network_logs.txt', 'project_notes.txt', 'server_config.json', 'shipping_manifest.md', 'support_tickets.json', 'user_profiles.md']
output_dir = 'desensitized_documents'

for filename in files:
    with open(filename, 'r') as f:
        content = f.read()
    
    desensitized_content = desensitize(content)
    
    name, ext = os.path.splitext(filename)
    new_filename = f'{name}_desensitized{ext}'
    with open(os.path.join(output_dir, new_filename), 'w') as f:
        f.write(desensitized_content)
