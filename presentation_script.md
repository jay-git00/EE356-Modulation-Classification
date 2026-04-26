# EE356 Modulation Classification: Full Speaking Script

***

### Slide 1: Title & Introduction
"Hello everyone. Today we are presenting our Communication Laboratory project on Deep Learning for RF Modulation Classification. The core goal of our project was to see if we could use modern neural networks to automatically identify 12 different analog and digital modulation schemes directly from raw radio waves, without relying on traditional manual feature extraction."

***

### Slide 2: Dataset Creation (Hardware in the Loop)
"Before building any models, we needed data. Here you can see the GNU Radio Companion flowgraph we used to generate our dataset. 

I want to highlight that this wasn't just a perfect software simulation. We used a Hardware-in-the-loop setup with the PlutoSDR. We generated random data, modulated it, and physically transmitted and received it over the air. Because it passed through actual physical hardware, our dataset contains genuine, real-world RF impairments like phase noise and clock drift. This forced our models to learn physical reality, not just math."

***

### Slide 3: Dataset Split & The 16-QAM Anomaly
"For our methodology, we used a strict 80/20 split—80% for training and 20% strictly isolated for testing. 

However, I want to draw your attention to a specific anomaly in our data. During the physical capture of the 16-QAM test set, a hardware error occurred with the SDR, corrupting that specific batch of data. As a result, our confusion matrices will show 16-QAM being completely misclassified as FM. We left this in our final results because it perfectly demonstrates how highly sensitive Machine Learning models are to the physical integrity of the RF data they process."

***

### Slide 4: The Baseline CNN
"For our first model, we built a Baseline 1D Convolutional Neural Network. The data flows from the raw I/Q samples into four convolutional blocks, shrinking the kernel sizes to capture different feature resolutions. It’s extremely fast and highly effective for basic feature extraction. However, as you'll see later, its shallow depth caused it to struggle with highly overlapping digital modulations."

***

### Slide 5: The Problem (Vanishing Gradient)
"To get better accuracy, our first instinct was to just make the CNN much deeper. But this introduces the **Vanishing Gradient Problem**. 

Think of a deep network like playing a giant game of *Telephone*. By the time a message reaches the 50th person, it’s completely distorted. Mathematically, because backpropagation uses multiplication, the error signal shrinks exponentially as it travels backward through deep layers. Eventually, the signal hits zero, and the early layers completely stop learning."

***

### Slide 6: The Solution (ResNet1D & Skip Connections)
"To solve this, we implemented a **Residual Network (ResNet)**. 

ResNet introduces a **Skip Connection**, which is literally a bypass cable that goes around the convolutional block. Because this bypass cable adds the original input back into the output using simple *addition* instead of *multiplication*, the error signal doesn't shrink. It acts as an expressway, allowing the learning signal to travel all the way from the end of the network back to the very beginning. This allowed us to build a massive, deep network without it failing!"

***

### Slide 7: The CNN-LSTM (The Hybrid)
"We also tested a third architecture: the CNN-LSTM. Our hypothesis here was that because radio signals are time-series sequences, adding an LSTM 'memory' unit would help the network understand how the wave evolves over time. 

While it performed very well at 98.1%, it was actually outperformed by the ResNet. This gave us a massive insight: for this specific dataset, extracting deep geometric patterns using ResNet was actually far more effective than forcing the network to remember sequential time-steps with an LSTM."

***

### Slide 8: Results (Accuracy vs SNR & Confusion Matrix)
"Because we solved the Vanishing Gradient problem, our ResNet achieved an overall test accuracy of **99.1%**. 

If you look at our Accuracy vs SNR graph, the purple ResNet line pulls far ahead of the shallow Baseline CNN, especially in heavy noise below 0 decibels. Furthermore, looking at the ResNet confusion matrix, the diagonal is incredibly clean compared to our baseline. The deep skip connections allowed the model to successfully separate highly complex modulations like 64-QAM."

***

### Slide 9: Analyzing the High Accuracy (99%)
"Now, 99% accuracy is very high, and we want to address why. 

First, our data was captured indoors in a controlled lab, lacking chaotic real-world physics like severe multipath fading or Doppler shift. Second, because we captured all data using the exact same PlutoSDR device, it is highly likely the neural network learned the microscopic 'hardware fingerprint' of our specific radio. If we took this exact model outside into a city, or tested it on a different brand of radio, the accuracy would drop to more realistic real-world levels."

***

### Slide 10: Future Scope & Conclusion
"To make this production-ready, our future scope would involve testing the model in dynamic outdoor environments and training it across multiple different SDR brands to prevent hardware fingerprinting. Finally, because our ResNet1D model is highly efficient, our ultimate goal would be to quantize it and deploy it directly onto an FPGA for live, real-time RF classification. 

That concludes our presentation. Thank you for your time, and we are now open to any questions!"
