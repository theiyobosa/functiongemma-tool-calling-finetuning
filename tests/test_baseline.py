import unittest
from baseline_eval import predicted,score,aggregate
class TestBaseline(unittest.TestCase):
    def test_native_nested(self):
        s='<start_function_call>call:foo{q:<escape>a,b{c}<escape>,x:[1,2.5,true,null,{k:<escape>v<escape>}] }<end_function_call>'
        route,cs=predicted(s)
        self.assertEqual(route,'call');self.assertEqual(cs,[{'name':'foo','arguments':{'q':'a,b{c}','x':[1,2.5,True,None,{'k':'v'}]}}])
    def test_invalid(self):
        for s in ('<start_function_call>call:foo{x:1}', '<start_function_call>call:foo{x:bad()}<end_function_call>','<start_function_call>call:foo{x:1,x:2}<end_function_call>'):
            self.assertEqual(predicted(s)[0],'malformed_call')
    def test_noncalls(self):
        self.assertEqual(predicted('Please provide the city?')[0],'clarify')
        self.assertEqual(predicted("I'm unable to access this service.")[0],'cannot')
        self.assertEqual(predicted('London is the capital.')[0],'other_text')
    def test_scoring(self):
        row={'row_id':1,'tools':[{'function':{'name':'weather','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city'],'additionalProperties':False}}}], 'target':{'decision':'call','tool':'weather','arguments':{'city':'Lagos'}}}
        correct=score(row,'<start_function_call>call:weather{city:<escape>Lagos<escape>}<end_function_call>')
        self.assertTrue(correct['exact_full_call']);self.assertTrue(correct['valid_available_call'])
        wrong=score(row,'<start_function_call>call:weather{city:<escape>Abuja<escape>}<end_function_call>')
        self.assertTrue(wrong['exact_tool']);self.assertFalse(wrong['exact_full_call'])
        self.assertEqual(aggregate([correct,wrong],{'weather'})['full_call_accuracy_over_expected_call_rows'],.5)
if __name__=='__main__':unittest.main()
