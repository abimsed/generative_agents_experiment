import unittest
from memory_system.audit import audit_current_course_facts, current_course_facts, audit_v6_reflection
from memory_system.run import build_prompt, reflection_prompt

COURSE_A='John Doe\nhttps://example.edu/faculty/johndoe\njohndoe@example.edu\nCS Building, Room 210\nOffice hours are posted on the website'
COURSE_B='Instructor: Richard Dine\nOffice: CS Building, Room 209\nMWF 10am (others by appointment)'

class SourceFactTests(unittest.TestCase):
    def check(self,field,text):
        return {x['code'] for x in audit_current_course_facts({field:text},COURSE_B,COURSE_A)}
    def test_ledger(self):
        f=current_course_facts(COURSE_B)
        self.assertEqual(f['rooms'],['Room 209'])
        self.assertEqual(f['scheduled_hours'],['MWF 10am'])
        self.assertEqual(f['emails'],[])
        self.assertFalse(f['mentions_website'])
    def test_v5_contamination_email_and_website(self):
        s='I understand that the syllabus lists Professor Richard Dine\'s contact information (email and office location) but explicitly states that office hours are posted on the website, rather than listing specific times or a location directly in this text.'
        flags=self.check('understanding',s)
        self.assertIn('invented_current_website_referral',flags)
        self.assertIn('invented_current_email_reference',flags)
    def test_v5_contamination_schedule_and_link(self):
        s='I am uncertain about the exact time and location of my office hours because they are not written here; I must visit the provided website link to find them.'
        flags=self.check('uncertainty',s)
        self.assertIn('invented_current_website_referral',flags)
    def test_appropriate_missing_booking(self):
        s='I know MWF 10am is listed in Room 209, but the alternate appointment procedure is unknown and I could look for contact details on the university directory.'
        self.assertFalse(self.check('understanding',s))
    def test_historical_reference_allowed(self):
        s='In my previous course, CS101, office hours were posted on the website.'
        self.assertFalse(self.check('reason',s))
    def test_denies_known_schedule(self):
        s='The schedule for office hours is not stated in the current syllabus.'
        self.assertIn('denies_known_schedule',self.check('understanding',s))
    def test_denies_known_room(self):
        s='The room location is unknown in Course B.'
        self.assertIn('denies_known_room',self.check('uncertainty',s))
    def test_reflection_does_not_fill(self):
        x={'what_changed':'The professor gave us the schedule.', 'what_i_learned':'', 'future_considerations':'In future courses I will check stated information first.'}
        review=audit_v6_reflection(x)
        self.assertEqual(x['what_i_learned'],'')
        self.assertTrue(review)

if __name__=='__main__': unittest.main()
