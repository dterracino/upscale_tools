"""
Unit tests for stopwatch.py module.

This test suite provides complete coverage of the Stopwatch class, including:
- Initialization and configuration
- start/stop/reset/lap controls
- Time properties and conversions
- Context manager functionality
- Output formatting and templates
- Rich library integration
"""

import unittest
from unittest.mock import Mock, patch, MagicMock, call
import time
import sys
import os

# Import the Stopwatch class using proper package import
from upscale_tools.stopwatch import Stopwatch


class TestStopwatchInitialization(unittest.TestCase):
    """Test suite for Stopwatch initialization."""
    
    def test_init_default(self):
        """Test default initialization."""
        sw = Stopwatch()
        self.assertIsNone(sw.name)
        self.assertFalse(sw.show_entry)
        self.assertFalse(sw.show_exit)
        self.assertFalse(sw.is_running)
        self.assertEqual(sw.total_seconds, 0.0)
    
    def test_init_with_name(self):
        """Test initialization with a name."""
        sw = Stopwatch(name="Test Task")
        self.assertEqual(sw.name, "Test Task")
        self.assertTrue(sw.show_entry)  # Should default to True with name
        self.assertTrue(sw.show_exit)   # Should default to True with name
    
    def test_init_with_explicit_show_flags(self):
        """Test initialization with explicit show_entry and show_exit flags."""
        sw = Stopwatch(name="Test", show_entry=False, show_exit=True)
        self.assertEqual(sw.name, "Test")
        self.assertFalse(sw.show_entry)
        self.assertTrue(sw.show_exit)
    
    def test_init_unnamed_with_show_exit(self):
        """Test initialization without name but with show_exit=True."""
        sw = Stopwatch(show_exit=True)
        self.assertIsNone(sw.name)
        self.assertFalse(sw.show_entry)  # Should be False because no name
        self.assertTrue(sw.show_exit)    # Explicitly set to True


class TestStopwatchControlMethods(unittest.TestCase):
    """Test suite for start/stop/reset methods."""
    
    def test_start(self):
        """Test starting the stopwatch."""
        sw = Stopwatch()
        self.assertFalse(sw.is_running)
        sw.start()
        self.assertTrue(sw.is_running)
    
    def test_start_twice_no_effect(self):
        """Test that calling start twice has no effect on the second call."""
        sw = Stopwatch()
        sw.start()
        start_time_1 = sw._start_time
        time.sleep(0.01)
        sw.start()  # Should not restart
        start_time_2 = sw._start_time
        self.assertEqual(start_time_1, start_time_2)
    
    def test_stop(self):
        """Test stopping the stopwatch."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        sw.stop()
        self.assertFalse(sw.is_running)
        self.assertGreater(sw.total_seconds, 0)
    
    def test_stop_twice_no_effect(self):
        """Test that calling stop twice has no effect on the second call."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        sw.stop()
        elapsed_1 = sw.total_seconds
        time.sleep(0.05)
        sw.stop()  # Should not change elapsed time
        elapsed_2 = sw.total_seconds
        self.assertAlmostEqual(elapsed_1, elapsed_2, places=4)
    
    def test_reset(self):
        """Test resetting the stopwatch."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        sw.stop()
        self.assertGreater(sw.total_seconds, 0)
        
        sw.reset()
        self.assertEqual(sw.total_seconds, 0.0)
        self.assertFalse(sw.is_running)
        self.assertEqual(len(sw.laps), 0)
    
    def test_start_stop_resume(self):
        """Test starting, stopping, and resuming the stopwatch."""
        sw = Stopwatch()
        
        # First run
        sw.start()
        time.sleep(0.05)
        sw.stop()
        elapsed_1 = sw.total_seconds
        
        # Resume
        sw.start()
        time.sleep(0.05)
        sw.stop()
        elapsed_2 = sw.total_seconds
        
        # Total elapsed should be sum of both periods
        self.assertGreater(elapsed_2, elapsed_1)
        self.assertGreater(elapsed_2, 0.09)  # Should be at least 0.1 seconds


class TestStopwatchLapFunctionality(unittest.TestCase):
    """Test suite for lap recording functionality."""
    
    def test_lap_basic(self):
        """Test basic lap recording."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        total = sw.lap("First lap")
        
        self.assertEqual(len(sw.laps), 1)
        self.assertGreater(total, 0)
    
    def test_lap_returns_total_time(self):
        """Test that lap() returns the total elapsed time."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        total = sw.lap()
        
        self.assertIsInstance(total, float)
        self.assertGreater(total, 0)
        self.assertAlmostEqual(total, sw.total_seconds, places=4)
    
    def test_multiple_laps(self):
        """Test recording multiple laps."""
        sw = Stopwatch()
        sw.start()
        
        time.sleep(0.03)
        sw.lap("Lap 1")
        
        time.sleep(0.03)
        sw.lap("Lap 2")
        
        time.sleep(0.03)
        sw.lap("Lap 3")
        
        self.assertEqual(len(sw.laps), 3)
        
        # Check lap structure: (description, split_time, total_time)
        lap1 = sw.laps[0]
        self.assertEqual(lap1[0], "Lap 1")
        self.assertGreater(lap1[1], 0)  # split time
        self.assertGreater(lap1[2], 0)  # total time
        
        # Each total time should be greater than the previous
        self.assertGreater(sw.laps[1][2], sw.laps[0][2])
        self.assertGreater(sw.laps[2][2], sw.laps[1][2])
    
    def test_lap_split_times(self):
        """Test that lap split times are calculated correctly."""
        sw = Stopwatch()
        sw.start()
        
        time.sleep(0.05)
        sw.lap("Lap 1")
        
        time.sleep(0.05)
        sw.lap("Lap 2")
        
        # First lap split should equal its total
        self.assertAlmostEqual(sw.laps[0][1], sw.laps[0][2], places=4)
        
        # Second lap split should be approximately the difference
        expected_split = sw.laps[1][2] - sw.laps[0][2]
        self.assertAlmostEqual(sw.laps[1][1], expected_split, places=4)
    
    def test_laps_property(self):
        """Test the laps property returns the correct list."""
        sw = Stopwatch()
        sw.start()
        sw.lap("Test")
        
        laps = sw.laps
        self.assertIsInstance(laps, list)
        self.assertEqual(len(laps), 1)
        self.assertEqual(laps[0][0], "Test")
    
    def test_reset_clears_laps(self):
        """Test that reset() clears all laps."""
        sw = Stopwatch()
        sw.start()
        sw.lap("Lap 1")
        sw.lap("Lap 2")
        
        self.assertEqual(len(sw.laps), 2)
        
        sw.reset()
        self.assertEqual(len(sw.laps), 0)


class TestStopwatchTimeProperties(unittest.TestCase):
    """Test suite for time properties and conversions."""
    
    def test_total_seconds_stopped(self):
        """Test total_seconds when stopwatch is stopped."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        sw.stop()
        
        elapsed = sw.total_seconds
        self.assertGreater(elapsed, 0.04)
        self.assertLess(elapsed, 0.1)
    
    def test_total_seconds_running(self):
        """Test total_seconds when stopwatch is running."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        
        elapsed_1 = sw.total_seconds
        time.sleep(0.05)
        elapsed_2 = sw.total_seconds
        
        # Should continue increasing while running
        self.assertGreater(elapsed_2, elapsed_1)
    
    def test_total_minutes(self):
        """Test total_minutes conversion."""
        sw = Stopwatch()
        sw._elapsed = 120.0  # Set to 2 minutes directly
        
        self.assertEqual(sw.total_minutes, 2.0)
    
    def test_total_hours(self):
        """Test total_hours conversion."""
        sw = Stopwatch()
        sw._elapsed = 7200.0  # Set to 2 hours directly
        
        self.assertEqual(sw.total_hours, 2.0)
    
    def test_total_milliseconds(self):
        """Test total_milliseconds conversion."""
        sw = Stopwatch()
        sw._elapsed = 1.5  # 1.5 seconds
        
        self.assertEqual(sw.total_milliseconds, 1500.0)
    
    def test_property_conversions_consistency(self):
        """Test that all time properties are consistent with each other."""
        sw = Stopwatch()
        sw._elapsed = 3661.0  # 1 hour, 1 minute, 1 second
        
        seconds = sw.total_seconds
        minutes = sw.total_minutes
        hours = sw.total_hours
        milliseconds = sw.total_milliseconds
        
        # Check conversions
        self.assertAlmostEqual(minutes, seconds / 60.0, places=6)
        self.assertAlmostEqual(hours, seconds / 3600.0, places=6)
        self.assertAlmostEqual(milliseconds, seconds * 1000.0, places=6)


class TestStopwatchFormatTime(unittest.TestCase):
    """Test suite for format_time static method."""
    
    def test_format_milliseconds(self):
        """Test formatting times less than 1 second."""
        self.assertEqual(Stopwatch.format_time(0.001), "1.00ms")
        self.assertEqual(Stopwatch.format_time(0.5), "500.00ms")
        self.assertEqual(Stopwatch.format_time(0.999), "999.00ms")
    
    def test_format_seconds(self):
        """Test formatting times less than 60 seconds."""
        self.assertEqual(Stopwatch.format_time(1.0), "1.00s")
        self.assertEqual(Stopwatch.format_time(30.5), "30.50s")
        self.assertEqual(Stopwatch.format_time(59.99), "59.99s")
    
    def test_format_minutes(self):
        """Test formatting times with minutes."""
        self.assertEqual(Stopwatch.format_time(60), "1m")
        self.assertEqual(Stopwatch.format_time(90), "1m 30s")
        self.assertEqual(Stopwatch.format_time(125), "2m 5s")
    
    def test_format_hours(self):
        """Test formatting times with hours."""
        self.assertEqual(Stopwatch.format_time(3600), "1h")
        self.assertEqual(Stopwatch.format_time(3660), "1h 1m")
        self.assertEqual(Stopwatch.format_time(3661), "1h 1m 1s")
        self.assertEqual(Stopwatch.format_time(7265), "2h 1m 5s")
    
    def test_format_zero(self):
        """Test formatting zero time."""
        result = Stopwatch.format_time(0.0)
        # Should be "0.00ms" since 0 < 1.0
        self.assertEqual(result, "0.00ms")
    
    def test_format_edge_cases(self):
        """Test edge cases in time formatting."""
        # Exactly 1 second
        self.assertEqual(Stopwatch.format_time(1.0), "1.00s")
        
        # Exactly 1 minute
        self.assertEqual(Stopwatch.format_time(60.0), "1m")
        
        # Exactly 1 hour
        self.assertEqual(Stopwatch.format_time(3600.0), "1h")
        
        # Just under 1 second (should be in ms)
        result = Stopwatch.format_time(0.999)
        self.assertIn("ms", result)
        
        # Hour with no minutes or seconds
        self.assertEqual(Stopwatch.format_time(3600), "1h")


class TestStopwatchStringRepresentations(unittest.TestCase):
    """Test suite for __str__ and __repr__ methods."""
    
    def test_str(self):
        """Test __str__ method."""
        sw = Stopwatch()
        sw._elapsed = 1.5
        
        result = str(sw)
        self.assertEqual(result, "1.50s")
    
    def test_str_uses_format_time(self):
        """Test that __str__ uses format_time method."""
        sw = Stopwatch()
        sw._elapsed = 0.5
        
        result = str(sw)
        self.assertEqual(result, "500.00ms")
    
    def test_repr_stopped(self):
        """Test __repr__ when stopwatch is stopped."""
        sw = Stopwatch(name="Test")
        sw._elapsed = 1.5
        
        result = repr(sw)
        self.assertIn("Stopwatch", result)
        self.assertIn("name='Test'", result)
        self.assertIn("elapsed=1.5000s", result)
        self.assertIn("status='Stopped'", result)
    
    def test_repr_running(self):
        """Test __repr__ when stopwatch is running."""
        sw = Stopwatch(name="Test")
        sw.start()
        
        result = repr(sw)
        self.assertIn("Stopwatch", result)
        self.assertIn("name='Test'", result)
        self.assertIn("status='Running'", result)
    
    def test_repr_no_name(self):
        """Test __repr__ with no name."""
        sw = Stopwatch()
        
        result = repr(sw)
        self.assertIn("name='None'", result)


class TestStopwatchContextManager(unittest.TestCase):
    """Test suite for context manager functionality (__enter__ and __exit__)."""
    
    def test_context_manager_basic(self):
        """Test basic context manager usage."""
        with Stopwatch() as sw:
            time.sleep(0.05)
            self.assertTrue(sw.is_running)
        
        # After exiting, should be stopped
        self.assertFalse(sw.is_running)
        self.assertGreater(sw.total_seconds, 0.04)
    
    def test_context_manager_returns_self(self):
        """Test that __enter__ returns the stopwatch instance."""
        sw = Stopwatch()
        with sw as returned:
            self.assertIs(returned, sw)
    
    def test_context_manager_resets_on_entry(self):
        """Test that entering context manager resets the stopwatch."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        sw.stop()
        
        # Should have some elapsed time
        self.assertGreater(sw.total_seconds, 0)
        
        # Enter context again - should reset
        with sw:
            # Should be reset to 0 at start
            self.assertLess(sw.total_seconds, 0.01)
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_context_manager_with_name_logs_entry(self, mock_log):
        """Test that context manager logs entry message when name is provided."""
        with Stopwatch(name="Test Task"):
            pass
        
        # Should have called _log at least twice (entry and exit)
        self.assertGreaterEqual(mock_log.call_count, 1)
        
        # Check that first call contains the name
        first_call = mock_log.call_args_list[0][0][0]
        self.assertIn("Test Task", first_call)
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_context_manager_no_name_no_log(self, mock_log):
        """Test that context manager doesn't log when no name is provided."""
        with Stopwatch():
            pass
        
        # Should not have called _log (no name, so show_entry and show_exit are False)
        self.assertEqual(mock_log.call_count, 0)
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_context_manager_logs_exit(self, mock_log):
        """Test that context manager logs exit message."""
        with Stopwatch(name="Test Task"):
            time.sleep(0.05)
        
        # Should have logged both entry and exit
        self.assertGreaterEqual(mock_log.call_count, 2)
        
        # Check exit message contains elapsed time
        exit_call = mock_log.call_args_list[-1][0][0]
        self.assertIn("Test Task", exit_call)
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_context_manager_explicit_flags(self, mock_log):
        """Test context manager with explicit show_entry and show_exit flags."""
        with Stopwatch(name="Test", show_entry=False, show_exit=True):
            pass
        
        # Should only log exit (1 call)
        self.assertEqual(mock_log.call_count, 1)


class TestStopwatchShowLaps(unittest.TestCase):
    """Test suite for show_laps method."""
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_show_laps_no_laps(self, mock_log):
        """Test show_laps when there are no laps."""
        sw = Stopwatch()
        sw.show_laps()
        
        # Should not log anything
        mock_log.assert_not_called()
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_show_laps_with_title(self, mock_log):
        """Test show_laps with default title."""
        sw = Stopwatch()
        sw.start()
        sw.lap("Test lap")
        sw.show_laps()
        
        # Should log title and lap info
        self.assertGreater(mock_log.call_count, 1)
        
        # Check that title was logged
        first_call = mock_log.call_args_list[0][0][0]
        self.assertIn("Laps recorded", first_call)
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_show_laps_without_title(self, mock_log):
        """Test show_laps without title."""
        sw = Stopwatch()
        sw.start()
        sw.lap("Test lap")
        sw.show_laps(title=None)
        
        # Should only log lap info, not title
        self.assertEqual(mock_log.call_count, 1)
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_show_laps_custom_title(self, mock_log):
        """Test show_laps with custom title."""
        sw = Stopwatch()
        sw.start()
        sw.lap("Test lap")
        sw.show_laps(title="My Custom Title")
        
        # Check that custom title was used
        first_call = mock_log.call_args_list[0][0][0]
        self.assertEqual(first_call, "My Custom Title")
    
    @patch('upscale_tools.stopwatch.Stopwatch._log')
    def test_show_laps_multiple(self, mock_log):
        """Test show_laps with multiple laps."""
        sw = Stopwatch()
        sw.start()
        sw.lap("Lap 1")
        sw.lap("Lap 2")
        sw.lap("Lap 3")
        sw.show_laps()
        
        # Should log title + 3 lap entries
        self.assertEqual(mock_log.call_count, 4)


class TestStopwatchClassMethods(unittest.TestCase):
    """Test suite for class methods and class attributes."""
    
    def test_reset_templates(self):
        """Test reset_templates class method."""
        # Save original templates
        original_entry = Stopwatch.ENTRY_TEMPLATE
        original_exit = Stopwatch.EXIT_TEMPLATE
        
        # Modify templates
        Stopwatch.ENTRY_TEMPLATE = "Custom Entry"
        Stopwatch.EXIT_TEMPLATE = "Custom Exit"
        
        # Reset
        Stopwatch.reset_templates()
        
        # Should be back to defaults
        self.assertEqual(Stopwatch.ENTRY_TEMPLATE, Stopwatch._DEFAULT_ENTRY_TEMPLATE)
        self.assertEqual(Stopwatch.EXIT_TEMPLATE, Stopwatch._DEFAULT_EXIT_TEMPLATE)
        
        # Restore for other tests
        Stopwatch.ENTRY_TEMPLATE = original_entry
        Stopwatch.EXIT_TEMPLATE = original_exit
    
    def test_custom_templates(self):
        """Test that custom templates can be set and used."""
        # Save original
        original_entry = Stopwatch.ENTRY_TEMPLATE
        original_exit = Stopwatch.EXIT_TEMPLATE
        
        try:
            # Set custom templates
            Stopwatch.ENTRY_TEMPLATE = "Starting: {name}"
            Stopwatch.EXIT_TEMPLATE = "Done: {name} in {elapsed_time}"
            
            with patch('upscale_tools.stopwatch.Stopwatch._log') as mock_log:
                with Stopwatch(name="Test"):
                    pass
                
                # Check entry message
                entry_call = mock_log.call_args_list[0][0][0]
                self.assertIn("Starting: Test", entry_call)
                
                # Check exit message
                exit_call = mock_log.call_args_list[1][0][0]
                self.assertIn("Done: Test in", exit_call)
        finally:
            # Restore
            Stopwatch.ENTRY_TEMPLATE = original_entry
            Stopwatch.EXIT_TEMPLATE = original_exit
    
    def test_use_rich_class_variable(self):
        """Test USE_RICH class variable exists and is boolean."""
        self.assertIsInstance(Stopwatch.USE_RICH, bool)


class TestStopwatchRichIntegration(unittest.TestCase):
    """Test suite for rich library integration."""
    
    @patch('upscale_tools.stopwatch._RICH_AVAILABLE', True)
    @patch('upscale_tools.stopwatch._console')
    def test_log_with_rich_available_and_enabled(self, mock_console):
        """Test _log uses rich.console when available and enabled."""
        # Save original
        original_use_rich = Stopwatch.USE_RICH
        
        try:
            Stopwatch.USE_RICH = True
            
            sw = Stopwatch()
            sw._log("Test message")
            
            mock_console.print.assert_called_once_with("Test message")
        finally:
            Stopwatch.USE_RICH = original_use_rich
    
    @patch('upscale_tools.stopwatch._RICH_AVAILABLE', False)
    @patch('builtins.print')
    def test_log_with_rich_unavailable(self, mock_print):
        """Test _log uses print when rich is unavailable."""
        sw = Stopwatch()
        sw._log("Test message")
        
        mock_print.assert_called_once_with("Test message")
    
    @patch('upscale_tools.stopwatch._RICH_AVAILABLE', True)
    @patch('builtins.print')
    def test_log_with_rich_disabled(self, mock_print):
        """Test _log uses print when rich is disabled via USE_RICH."""
        # Save original
        original_use_rich = Stopwatch.USE_RICH
        
        try:
            Stopwatch.USE_RICH = False
            
            sw = Stopwatch()
            sw._log("Test message")
            
            mock_print.assert_called_once_with("Test message")
        finally:
            Stopwatch.USE_RICH = original_use_rich


class TestStopwatchEdgeCases(unittest.TestCase):
    """Test suite for edge cases and boundary conditions."""
    
    def test_lap_without_starting(self):
        """Test recording a lap without starting the stopwatch."""
        sw = Stopwatch()
        total = sw.lap("Test")
        
        # Should return 0 since nothing has elapsed
        self.assertEqual(total, 0.0)
        self.assertEqual(len(sw.laps), 1)
        self.assertEqual(sw.laps[0][1], 0.0)  # split time
        self.assertEqual(sw.laps[0][2], 0.0)  # total time
    
    def test_multiple_reset_calls(self):
        """Test calling reset multiple times."""
        sw = Stopwatch()
        sw.start()
        time.sleep(0.05)
        sw.stop()
        
        sw.reset()
        sw.reset()
        sw.reset()
        
        # Should still be at 0
        self.assertEqual(sw.total_seconds, 0.0)
        self.assertFalse(sw.is_running)
    
    def test_very_short_duration(self):
        """Test with very short duration."""
        sw = Stopwatch()
        sw.start()
        # Don't sleep - just stop immediately
        sw.stop()
        
        # Should have some very small positive elapsed time
        self.assertGreaterEqual(sw.total_seconds, 0.0)
    
    def test_lap_with_empty_description(self):
        """Test lap with empty string description."""
        sw = Stopwatch()
        sw.start()
        sw.lap("")
        
        self.assertEqual(len(sw.laps), 1)
        self.assertEqual(sw.laps[0][0], "")
    
    def test_is_running_property_read_only(self):
        """Test that is_running property reflects internal state."""
        sw = Stopwatch()
        self.assertFalse(sw.is_running)
        
        sw.start()
        self.assertTrue(sw.is_running)
        
        sw.stop()
        self.assertFalse(sw.is_running)


class TestStopwatchIntegration(unittest.TestCase):
    """Integration tests for Stopwatch class."""
    
    def test_full_workflow(self):
        """Test a complete workflow: start, lap, stop, resume, lap, stop."""
        sw = Stopwatch(name="Integration Test")
        
        # First session
        sw.start()
        self.assertTrue(sw.is_running)
        
        time.sleep(0.05)
        sw.lap("Phase 1")
        self.assertEqual(len(sw.laps), 1)
        
        time.sleep(0.05)
        sw.stop()
        self.assertFalse(sw.is_running)
        elapsed_after_first = sw.total_seconds
        
        # Pause
        time.sleep(0.05)
        elapsed_after_pause = sw.total_seconds
        # Should not have changed during pause
        self.assertAlmostEqual(elapsed_after_first, elapsed_after_pause, places=4)
        
        # Resume
        sw.start()
        self.assertTrue(sw.is_running)
        
        time.sleep(0.05)
        sw.lap("Phase 2")
        self.assertEqual(len(sw.laps), 2)
        
        sw.stop()
        final_elapsed = sw.total_seconds
        
        # Final should be greater than after first session
        self.assertGreater(final_elapsed, elapsed_after_first)
    
    def test_context_manager_with_laps(self):
        """Test using context manager with lap recording."""
        with Stopwatch(name="Context Test", show_entry=False, show_exit=False) as sw:
            time.sleep(0.03)
            sw.lap("Step 1")
            
            time.sleep(0.03)
            sw.lap("Step 2")
            
            time.sleep(0.03)
            sw.lap("Step 3")
        
        # Should have 3 laps
        self.assertEqual(len(sw.laps), 3)
        
        # Total should be approximately 0.09 seconds (3 * 0.03)
        self.assertGreater(sw.total_seconds, 0.08)
        
        # Each lap should have increasing total times
        self.assertGreater(sw.laps[1][2], sw.laps[0][2])
        self.assertGreater(sw.laps[2][2], sw.laps[1][2])


if __name__ == '__main__':
    unittest.main()
