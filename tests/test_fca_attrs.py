import unittest

from fcahbo.features.fca_attrs import (
    cross_attrs,
    family,
    hint_attrs,
    off_set,
    plan_attrs,
    plan_info,
    plan_tables,
    sql_attrs,
    table_attrs,
)

# The 26 arms of the PostgreSQL extension (notebook 06 §1).
ARMS = [0, 64, 34, 98, 32, 3, 5, 19, 99, 33, 96, 2, 66, 37, 53,
        20, 49, 1, 21, 18, 48, 65, 67, 36, 101, 35]

NL_PLAN = {
    "Node Type": "Nested Loop",
    "Total Cost": 100.0,
    "Plan Rows": 1000.0,
    "Plans": [
        {
            "Node Type": "Seq Scan",
            "Relation Name": "t1",
            "Alias": "t1",
            "Plan Rows": 100.0,
        },
        {
            "Node Type": "Index Scan",
            "Relation Name": "t2",
            "Alias": "t2",
            "Plan Rows": 10.0,
            "Index Cond": "t1.k = t2.k",
        },
    ],
}


class OffSetTest(unittest.TestCase):
    def test_zero_disables_nothing(self):
        self.assertEqual(off_set(0), frozenset())

    def test_bit_six_is_nested_loop(self):
        self.assertEqual(off_set(64), frozenset({"NL"}))

    def test_arm_98_disables_expected_operators(self):
        # Arm 3 of the extension: nested loop, merge join, index scan.
        self.assertEqual(
            off_set(98),
            frozenset({"NL", "MJ", "Idx"}),
        )

    def test_all_masks_stay_within_the_seven_switches(self):
        for mask in range(128):
            self.assertLessEqual(len(off_set(mask)), 7)


class HintAttrsTest(unittest.TestCase):
    def test_single_join_hint(self):
        attrs = hint_attrs(64)
        self.assertIn("off:NL", attrs)
        self.assertIn("only_join_hints", attrs)
        self.assertIn("INL_blocked", attrs)
        self.assertNotIn("off:MJ", attrs)

    def test_arm_34_blocks_merge_join_and_index(self):
        attrs = hint_attrs(34)
        self.assertIn("off:MJ", attrs)
        self.assertIn("off:Idx", attrs)
        self.assertIn("off:any_index", attrs)

    def test_blocking_all_index_disables_inl(self):
        # Bitmap INL survives Idx+IdxOnly; blocking every index operator
        # (mask 14) does, and also sets off:all_index.
        self.assertNotIn("INL_blocked", hint_attrs(6))
        self.assertIn("off:Idx+IdxOnly", hint_attrs(6))
        self.assertIn("INL_blocked", hint_attrs(14))
        self.assertIn("off:all_index", hint_attrs(14))

    def test_no_hints_keeps_everything(self):
        self.assertEqual(hint_attrs(0), frozenset())


class PlanAttrsTest(unittest.TestCase):
    def setUp(self):
        self.info = plan_info(NL_PLAN)

    def test_tables(self):
        self.assertEqual(plan_tables(NL_PLAN), {"t1", "t2"})

    def test_index_nested_loop_detected(self):
        self.assertEqual(self.info["inl"], {"t2"})

    def test_root_join_and_left_deep(self):
        self.assertEqual(self.info["root_join"], "NL")
        self.assertTrue(self.info["left_deep"])

    def test_plan_attributes(self):
        attrs = plan_attrs(self.info)
        self.assertIn("def:op=NL", attrs)
        self.assertIn("def:Seq(t1)", attrs)
        self.assertIn("def:Idx(t2)", attrs)
        self.assertIn("def:root_join=NL", attrs)
        self.assertIn("def:left_deep", attrs)
        self.assertIn("def:INL(t2)", attrs)
        self.assertIn("def:#INL≥1", attrs)


class CrossAttrsTest(unittest.TestCase):
    def test_no_hints_offends_nothing(self):
        info = plan_info(NL_PLAN)
        self.assertIn("x:no_def_op_off", cross_attrs(info, 0))

    def test_root_join_off(self):
        info = plan_info(NL_PLAN)
        self.assertIn("x:root_join_off", cross_attrs(info, 64))

    def test_index_hints_break_the_default_inl(self):
        info = plan_info(NL_PLAN)
        # Mask 6 turns off Idx and IdxOnly, enough for the INL flag...
        attrs = cross_attrs(info, 6)
        self.assertIn("x:def_INL_broken", attrs)
        # ...but a Seq Scan stays available, so no scan wipeout.
        self.assertNotIn("x:all_def_scans_off", attrs)


class SqlAttrsTest(unittest.TestCase):
    def test_two_table_query(self):
        # Implicit join style: the join equality lives in the WHERE
        # clause, as in the HBO dataset queries.
        attrs = sql_attrs(
            "SELECT * FROM a, b "
            "WHERE a.k = b.k AND a.x = 1 AND b.name LIKE 'q%'"
        )
        self.assertIn("tbl:a", attrs)
        self.assertIn("tbl:b", attrs)
        self.assertIn("join:a–b", attrs)
        self.assertIn("a:eq", attrs)
        self.assertIn("b:LIKE", attrs)
        self.assertNotIn("join_graph:cyclic", attrs)

    def test_cyclic_join_graph(self):
        attrs = sql_attrs(
            "SELECT * FROM a, b, c, d "
            "WHERE a.k = b.k AND b.j = c.j "
            "AND c.l = d.l AND d.m = a.n"
        )
        self.assertIn("join_graph:cyclic", attrs)


class TableAttrsTest(unittest.TestCase):
    def test_counts_thresholds(self):
        attrs = table_attrs({"t1", "t2", "t3", "t4"})
        self.assertIn("tbl:t1", attrs)
        self.assertIn("tables≥4", attrs)
        self.assertNotIn("tables≥6", attrs)


class FamilyTest(unittest.TestCase):
    def test_tpch_queries_are_their_own_family(self):
        self.assertEqual(family("TPCH", "q1"), "Tq1")

    def test_job_variants_share_a_family(self):
        self.assertEqual(family("JOB", "10a"), "I10")
        self.assertEqual(family("JOB", "10b"), "I10")

    def test_sq_prefix(self):
        self.assertEqual(family("SQ", "q7_7a48"), "I7")

    def test_unparseable_query_raises(self):
        with self.assertRaises(ValueError):
            family("JOB", "nonsense")


if __name__ == "__main__":
    unittest.main()