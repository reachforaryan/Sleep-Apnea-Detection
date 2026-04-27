import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { UploadCloud, Activity, User, Ruler, Weight, ArrowRight, Music, Brain, Briefcase } from 'lucide-react';
import { BentoCard } from './BentoCards';

export const Onboarding = () => {
  const navigate = useNavigate();
  const [formData, setFormData] = useState({
    age: '',
    gender: 'male',
    height: '',
    weight: '',
    stressLevel: '5',
    jobType: 'sedentary',
  });
  const [file, setFile] = useState(null);
  const [isHovering, setIsHovering] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({ ...prev, [name]: value }));
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsHovering(true);
  };

  const handleDragLeave = () => {
    setIsHovering(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsHovering(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      setFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      setFile(e.target.files[0]);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) return;
    setIsSubmitting(true);
    
    const submitData = new FormData();
    submitData.append('file', file);
    submitData.append('age', formData.age);
    submitData.append('gender', formData.gender);
    submitData.append('height', formData.height);
    submitData.append('weight', formData.weight);
    submitData.append('stressLevel', formData.stressLevel);
    submitData.append('jobType', formData.jobType);

    try {
      const startTime = Date.now();
      
      const response = await fetch('/api/analyze', {
        method: 'POST',
        body: submitData,
      });
      
      if (!response.ok) {
        throw new Error('Analysis failed');
      }
      
      const data = await response.json();
      
      // Artificial delay for UX (minimum 5 seconds)
      const elapsedTime = Date.now() - startTime;
      if (elapsedTime < 5000) {
        await new Promise(resolve => setTimeout(resolve, 5000 - elapsedTime));
      }
      
      setIsSubmitting(false);
      navigate('/dashboard', { state: { analysisData: data } });
    } catch (error) {
      console.error('Submission error:', error);
      setIsSubmitting(false);
      // Fallback
      navigate('/dashboard');
    }
  };

  return (
    <div className="min-h-screen bg-sleep-950 text-white p-4 md:p-8 font-sans flex flex-col items-center justify-center">
      <div className="w-full max-w-5xl">
        <header className="mb-10 text-center">
          <h1 className="text-4xl md:text-5xl font-extrabold text-white mb-4">
            Sleep Analysis Prototype
          </h1>
          <p className="text-sleep-400 max-w-2xl mx-auto text-lg">
            Upload your overnight audio recording and provide essential clinical metrics to generate a diagnostic report.
          </p>
        </header>

        <form onSubmit={handleSubmit} className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Physiological Metrics Column */}
          <BentoCard title="Clinical & Psychological Factors" className="flex flex-col gap-6">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 gap-y-6">
              
              {/* Age */}
              <div className="space-y-2">
                <label className="text-sm text-sleep-300 flex items-center gap-2">
                  <User size={16} /> Age
                </label>
                <input 
                  type="number" 
                  name="age"
                  value={formData.age}
                  onChange={handleInputChange}
                  placeholder="Years"
                  required
                  className="w-full bg-sleep-900/50 border border-sleep-700 rounded-lg p-3 text-white focus:outline-none focus:border-brand-accent transition-colors"
                />
              </div>

              {/* Gender */}
              <div className="space-y-2">
                <label className="text-sm text-sleep-300 flex items-center gap-2">
                  <Activity size={16} /> Biological Sex
                </label>
                <select 
                  name="gender"
                  value={formData.gender}
                  onChange={handleInputChange}
                  className="w-full bg-sleep-900/50 border border-sleep-700 rounded-lg p-3 text-white focus:outline-none focus:border-brand-accent transition-colors appearance-none"
                >
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                  <option value="other">Other</option>
                </select>
              </div>

              {/* Height */}
              <div className="space-y-2">
                <label className="text-sm text-sleep-300 flex items-center gap-2">
                  <Ruler size={16} /> Height (cm)
                </label>
                <input 
                  type="number" 
                  name="height"
                  value={formData.height}
                  onChange={handleInputChange}
                  placeholder="e.g. 175"
                  required
                  className="w-full bg-sleep-900/50 border border-sleep-700 rounded-lg p-3 text-white focus:outline-none focus:border-brand-accent transition-colors"
                />
              </div>

              {/* Weight */}
              <div className="space-y-2">
                <label className="text-sm text-sleep-300 flex items-center gap-2">
                  <Weight size={16} /> Weight (kg)
                </label>
                <input 
                  type="number" 
                  name="weight"
                  value={formData.weight}
                  onChange={handleInputChange}
                  placeholder="e.g. 80"
                  required
                  className="w-full bg-sleep-900/50 border border-sleep-700 rounded-lg p-3 text-white focus:outline-none focus:border-brand-accent transition-colors"
                />
              </div>

              {/* Stress Level */}
              <div className="space-y-2">
                <label className="text-sm text-sleep-300 flex items-center gap-2">
                  <Brain size={16} /> Daily Stress Level (1-10)
                </label>
                <div className="flex items-center gap-4">
                  <input 
                    type="range" 
                    name="stressLevel"
                    min="1"
                    max="10"
                    value={formData.stressLevel}
                    onChange={handleInputChange}
                    className="w-full accent-brand-accent"
                  />
                  <span className="text-white font-bold w-6 text-center">{formData.stressLevel}</span>
                </div>
              </div>

              {/* Job Activity Type */}
              <div className="space-y-2">
                <label className="text-sm text-sleep-300 flex items-center gap-2">
                  <Briefcase size={16} /> Work Environment
                </label>
                <select 
                  name="jobType"
                  value={formData.jobType}
                  onChange={handleInputChange}
                  className="w-full bg-sleep-900/50 border border-sleep-700 rounded-lg p-3 text-white focus:outline-none focus:border-brand-accent transition-colors appearance-none"
                >
                  <option value="sedentary">Sedentary (Desk Job)</option>
                  <option value="active">Active (On feet often)</option>
                  <option value="physical">High Physical Labor</option>
                  <option value="high-stress">High Stress / Executive</option>
                </select>
              </div>

            </div>
          </BentoCard>

          {/* Audio Upload Column */}
          <div className="flex flex-col gap-8">
            <BentoCard title="Acoustic Data" className="flex-grow">
              <div 
                className={`flex-grow border-2 border-dashed rounded-xl flex flex-col items-center justify-center p-8 transition-colors ${
                  isHovering ? 'border-brand-accent bg-brand-accent/5' : 'border-sleep-600 hover:border-sleep-500'
                }`}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
              >
                <div className="bg-sleep-800 p-4 rounded-full mb-4">
                  <UploadCloud size={40} className={isHovering ? 'text-brand-accent' : 'text-sleep-400'} />
                </div>
                {file ? (
                  <div className="text-center">
                    <p className="text-lg font-bold text-brand-accent mb-2 flex items-center justify-center gap-2">
                      <Music size={20} /> {file.name}
                    </p>
                    <p className="text-sm text-sleep-400">Ready for analysis</p>
                  </div>
                ) : (
                  <div className="text-center">
                    <p className="text-lg font-bold text-white mb-2">Drag and drop your audio file here</p>
                    <p className="text-sm text-sleep-400 mb-6">Supports .wav, .mp3, or .m4a (Max 500MB)</p>
                    
                    <label className="cursor-pointer bg-sleep-700 hover:bg-sleep-600 text-white px-6 py-3 rounded-lg font-medium transition-colors">
                      Browse Files
                      <input 
                        type="file" 
                        accept="audio/*" 
                        className="hidden" 
                        onChange={handleFileChange}
                        required
                      />
                    </label>
                  </div>
                )}
              </div>
            </BentoCard>

            {/* Submit Area */}
            <BentoCard className="flex flex-row items-center justify-between !p-5 bg-gradient-to-r from-sleep-800 to-sleep-900 border border-sleep-700">
              <div>
                <h3 className="font-bold text-lg text-white">Generate Report</h3>
                <p className="text-sm text-sleep-400">Analysis takes approx. 2-3 minutes</p>
              </div>
              <button 
                type="submit"
                className={`flex items-center gap-2 px-8 py-4 rounded-xl font-bold text-sleep-950 transition-all ${
                  file && formData.age && formData.height && formData.weight && !isSubmitting
                    ? 'bg-brand-accent hover:bg-opacity-90 hover:scale-105 shadow-[0_0_20px_rgba(110,231,183,0.3)]'
                    : 'bg-sleep-600 cursor-not-allowed text-sleep-900 border border-sleep-800'
                }`}
                disabled={!(file && formData.age && formData.height && formData.weight) || isSubmitting}
              >
                {isSubmitting ? 'Processing Audio...' : (
                  <>Analyze Night <ArrowRight size={20} /></>
                )}
              </button>
            </BentoCard>
          </div>

        </form>
      </div>
    </div>
  );
};
