import unittest
from ni.emotion.amygdala import EmotionalSystem, EmotionType

class TestEmotion(unittest.TestCase):
    def test_default_dominant_is_neutral(self):
        self.assertEqual(EmotionalSystem().get_dominant_emotion(), EmotionType.NEUTRAL)

    def test_tag_clamps_intensity_and_valence(self):
        em = EmotionalSystem()
        tag = em.tag_experience(EmotionType.REWARD, intensity=5.0, valence=9.0)
        self.assertEqual(tag.intensity, 1.0); self.assertEqual(tag.valence, 1.0)

    def test_dominant_emotion_after_tagging(self):
        em = EmotionalSystem()
        for _ in range(5):
            em.tag_experience(EmotionType.REWARD, intensity=0.9, valence=0.8)
        self.assertEqual(em.get_dominant_emotion(), EmotionType.REWARD)

    def test_empty_tags_give_baseline_weight(self):
        self.assertEqual(EmotionalSystem().compute_memory_weight([]), 0.1)

    def test_strong_novelty_forms_memory(self):
        em = EmotionalSystem()
        tag = em.tag_experience(EmotionType.NOVELTY, intensity=1.0, valence=0.3)
        self.assertTrue(em.should_form_memory([tag]))

    def test_weak_tags_do_not_form_memory(self):
        em = EmotionalSystem()
        tag = em.tag_experience(EmotionType.NOVELTY, intensity=0.05, valence=0.1)
        self.assertFalse(em.should_form_memory([tag]))

    def test_decay_reduces_emotion_levels(self):
        em = EmotionalSystem()
        em.tag_experience(EmotionType.REWARD, intensity=1.0, valence=1.0)
        before = abs(em.current_emotions[EmotionType.REWARD])
        em.decay(dt=1.0)
        self.assertLess(abs(em.current_emotions[EmotionType.REWARD]), before)

    def test_emotional_state_dict_uses_names(self):
        em = EmotionalSystem()
        state = em.get_emotional_state()
        self.assertIn("NEUTRAL", state)

    def test_repr_does_not_crash_after_tagging(self):
        em = EmotionalSystem()
        em.tag_experience(EmotionType.REWARD, intensity=1.0, valence=1.0)
        self.assertIn("REWARD", repr(em))

if __name__ == "__main__":
    unittest.main()
