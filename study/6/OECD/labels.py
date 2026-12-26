import xml.etree.ElementTree as e
r=e.parse('meta.xml')
codes={c.get('id'):next((n.text for n in c.findall('{*}Name') if 'en' in n.attrib.values()),'') for c in r.findall(".//{*}Codelist[@id='CL_DIAGNOSTIC_TYPE']/{*}Code")}
