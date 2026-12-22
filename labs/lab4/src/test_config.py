import sys, unittest, json, xml.etree.ElementTree as ET
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from patch_config import patch_agent, patch_rules
from find_alert import find_alert

class ConfigTests(unittest.TestCase):
    def test_variant(self):
        rule = ET.parse(ROOT / 'config/local_rules.xml').find('rule')
        self.assertEqual(rule.attrib, {'id':'100012', 'level':'8'})
        self.assertEqual(rule.findtext('if_sid'), '31100')
        self.assertEqual(rule.findtext('match'), 'onerror=alert')
        self.assertEqual(rule.findtext('mitre/id'), 'T1189')
    def test_agent_adds_both(self):
        out = patch_agent('<ossec_config></ossec_config>')
        self.assertEqual(len(ET.fromstring(out).findall('localfile')), 2)
    def test_agent_no_duplicate(self):
        out = patch_agent('<ossec_config><localfile><location>/var/log/auth.log</location></localfile></ossec_config>')
        self.assertEqual(out.count('/var/log/auth.log'), 1)
        self.assertEqual(out, patch_agent(out))
    def test_multi_root_agent(self):
        out = patch_agent('<ossec_config></ossec_config><ossec_config></ossec_config>')
        self.assertEqual(out.count('/var/log/nginx/access.log'), 1)
    def test_rule_preserves_other(self):
        src = '<group name="test,"><rule id="100001" level="3"><description>Keep</description></rule></group>'
        out = patch_rules(src)
        self.assertIn(src, out)
        self.assertEqual(out, patch_rules(out))
    def test_rule_replaces_existing(self):
        out = patch_rules('<group name="test,"><rule id="100012" level="1"><description>Old</description></rule></group>')
        self.assertNotIn('Old', out)
        self.assertIn('level="8"', out)
    def test_duplicate_rejected(self):
        s = '<group name="x,"><rule id="100012" level="1"></rule></group>'
        with self.assertRaises(ValueError): patch_rules(s+s)
    def test_alert_selector(self):
        fixture = {'rule':{'id':'100012','level':8,'mitre':{'id':['T1189']}},'agent':{'name':'ubuntu-target'},'full_log':'marker123'}
        self.assertEqual(find_alert(['bad json',json.dumps(fixture)], 'marker123'), fixture)
        self.assertIsNone(find_alert([json.dumps(fixture)], 'old_marker'))
        fixture['rule']['level'] = 1
        self.assertIsNone(find_alert([json.dumps(fixture)], 'marker123'))
    def test_signature_offline(self):
        sig = ET.parse(ROOT/'config/local_rules.xml').findtext('rule/match')
        self.assertIn(sig, 'GET /?x=%3Cimg%20src=x%20onerror=alert(1)%3E HTTP/1.1')
        self.assertNotIn(sig, 'GET /?q=hello HTTP/1.1')
        self.assertNotIn(sig, 'GET /?cmd=1 HTTP/1.1')

if __name__ == '__main__': unittest.main(verbosity=2)
