// Frontend JavaScript for Glucose Prediction App

// DOM Elements
const form = document.getElementById('predictionForm');
const resultsCard = document.getElementById('resultsCard');
const loadingOverlay = document.getElementById('loadingOverlay');
const errorMessage = document.getElementById('errorMessage');
const errorText = document.getElementById('errorText');

// Result elements
const predictionValue = document.getElementById('predictionValue');
const riskBadge = document.getElementById('riskBadge');
const narrativeText = document.getElementById('narrativeText');
const counterfactualSection = document.getElementById('counterfactualSection');
const counterfactualText = document.getElementById('counterfactualText');
const driversContainer = document.getElementById('driversContainer');
const nutritionGrid = document.getElementById('nutritionGrid');

// Feature name mapping for better display
const featureNameMap = {
    'Carbo': 'Carbohydrates',
    'Bolus': 'Insulin Dose',
    'Gly_0': 'Current Glucose',
    'Gly_30b': 'Glucose Trend',
    'Fibers': 'Dietary Fiber',
    'Lipids': 'Fat Content',
    'Ins_history': 'Active Insulin',
    'GL': 'Glycemic Load',
    'GI': 'Glycemic Index',
    'Energy': 'Calories',
    'Proteins': 'Protein',
    'MUFA': 'Monounsaturated Fat',
    'PUFA': 'Polyunsaturated Fat',
    'SAFA': 'Saturated Fat',
    'Cholesterol': 'Cholesterol'
};

// Image Upload Elements
const foodImageInput = document.getElementById('foodImage');
const imagePreviewContainer = document.getElementById('imagePreviewContainer');
const imagePreview = document.getElementById('imagePreview');
const removeImageBtn = document.getElementById('removeImageBtn');
const fileNameDisplay = document.getElementById('fileName');
let currentImageData = null; // Store base64 string

// Handle image selection
foodImageInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        // Show file name
        fileNameDisplay.textContent = file.name;

        // Read and preview image
        const reader = new FileReader();
        reader.onload = (event) => {
            imagePreview.src = event.target.result;
            imagePreviewContainer.style.display = 'inline-block';

            // Extract base64 without prefix
            currentImageData = event.target.result;
        };
        reader.readAsDataURL(file);
    }
});

// Remove image
removeImageBtn.addEventListener('click', () => {
    foodImageInput.value = '';
    imagePreview.src = '';
    imagePreviewContainer.style.display = 'none';
    fileNameDisplay.textContent = '';
    currentImageData = null;
});

// Form submission handler
form.addEventListener('submit', async (e) => {
    e.preventDefault();

    // Validate that at least one of description or image is provided
    const description = document.getElementById('foodDescription').value.trim();
    if (!description && !currentImageData) {
        showError("Please enter a food description or upload a photo.");
        return;
    }

    // Hide previous results and errors
    resultsCard.style.display = 'none';
    errorMessage.style.display = 'none';

    // Show loading
    loadingOverlay.style.display = 'flex';

    try {
        // Gather form data
        const formData = {
            food_description: description || null,
            image_data: currentImageData || null,
            current_glucose: parseFloat(document.getElementById('currentGlucose').value),
            glucose_history: [
                parseFloat(document.getElementById('gly30').value),
                parseFloat(document.getElementById('gly25').value),
                parseFloat(document.getElementById('gly20').value),
                parseFloat(document.getElementById('gly15').value),
                parseFloat(document.getElementById('gly10').value),
                parseFloat(document.getElementById('gly5').value)
            ],
            bolus_insulin: parseFloat(document.getElementById('bolusInsulin').value),
            active_insulin: parseFloat(document.getElementById('activeInsulin').value)
        };

        // Make API request
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Prediction failed');
        }

        const result = await response.json();

        // Display results
        displayResults(result);

        // Scroll to results
        resultsCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    } catch (error) {
        console.error('Error:', error);
        showError(error.message);
    } finally {
        loadingOverlay.style.display = 'none';
    }
});

// Display results function
function displayResults(result) {
    // Prediction value
    predictionValue.textContent = Math.round(result.predicted_bg_60);

    // Risk badge
    const riskLevel = result.risk_level.toLowerCase().replace('_', '-');
    riskBadge.textContent = result.risk_level.replace('_', ' ');
    riskBadge.className = `risk-badge ${riskLevel}`;

    // Narrative
    narrativeText.textContent = result.narrative;

    // Counterfactual
    if (result.counterfactual) {
        counterfactualText.textContent = result.counterfactual;
        counterfactualSection.style.display = 'block';
    } else {
        counterfactualSection.style.display = 'none';
    }

    // Top drivers
    driversContainer.innerHTML = '';
    result.top_drivers.forEach(driver => {
        const driverElement = createDriverElement(driver);
        driversContainer.appendChild(driverElement);
    });

    // Nutritional information
    nutritionGrid.innerHTML = '';
    const nutrition = result.nutritional_info;

    const nutritionItems = [
        { label: 'Calories', value: Math.round(nutrition.energy), unit: 'kcal' },
        { label: 'Carbs', value: Math.round(nutrition.carbs), unit: 'g' },
        { label: 'Protein', value: Math.round(nutrition.protein), unit: 'g' },
        { label: 'Fat', value: Math.round(nutrition.fat), unit: 'g' },
        { label: 'Fiber', value: Math.round(nutrition.fiber), unit: 'g' },
        { label: 'GI', value: Math.round(nutrition.gi), unit: '' },
        { label: 'GL', value: Math.round(nutrition.gl), unit: '' },
        { label: 'Cholesterol', value: Math.round(nutrition.cholesterol), unit: 'mg' }
    ];

    nutritionItems.forEach(item => {
        const nutritionElement = createNutritionElement(item);
        nutritionGrid.appendChild(nutritionElement);
    });

    // Show results card
    resultsCard.style.display = 'block';
}

// Create driver element
function createDriverElement(driver) {
    const div = document.createElement('div');
    div.className = 'driver-item';

    const displayName = featureNameMap[driver.feature] || driver.feature;
    const impactClass = driver.impact.toLowerCase();

    div.innerHTML = `
        <div class="driver-header">
            <span class="driver-name">${displayName}</span>
            <span class="driver-impact ${impactClass}">${driver.impact}</span>
        </div>
        <div class="driver-details">
            <span>Value: ${formatValue(driver.feature, driver.feature_value)}</span>
            <span>Impact: ${driver.shap_value > 0 ? '+' : ''}${driver.shap_value.toFixed(2)} mg/dL</span>
        </div>
    `;

    return div;
}

// Create nutrition element
function createNutritionElement(item) {
    const div = document.createElement('div');
    div.className = 'nutrition-item';

    div.innerHTML = `
        <div class="nutrition-label">${item.label}</div>
        <div class="nutrition-value">${item.value}${item.unit}</div>
    `;

    return div;
}

// Format value based on feature type
function formatValue(feature, value) {
    if (feature.includes('Gly')) {
        return `${Math.round(value)} mg/dL`;
    } else if (feature === 'Bolus' || feature === 'Ins_history') {
        return `${value.toFixed(1)} U`;
    } else if (feature === 'Carbo' || feature === 'Proteins' || feature === 'Lipids' ||
        feature === 'MUFA' || feature === 'PUFA' || feature === 'SAFA' || feature === 'Fibers') {
        return `${Math.round(value)} g`;
    } else if (feature === 'Energy') {
        return `${Math.round(value)} kcal`;
    } else if (feature === 'Cholesterol') {
        return `${Math.round(value)} mg`;
    } else if (feature === 'GI' || feature === 'GL') {
        return Math.round(value);
    }
    return value.toFixed(1);
}

// Show error message
function showError(message) {
    errorText.textContent = message;
    errorMessage.style.display = 'flex';

    // Auto-hide after 5 seconds
    setTimeout(() => {
        errorMessage.style.display = 'none';
    }, 5000);
}

// Auto-fill demo data (for testing)
function fillDemoData() {
    document.getElementById('foodDescription').value = '2 slices of pepperoni pizza with a side salad';
    document.getElementById('currentGlucose').value = '115';
    document.getElementById('gly30').value = '100';
    document.getElementById('gly25').value = '102';
    document.getElementById('gly20').value = '105';
    document.getElementById('gly15').value = '108';
    document.getElementById('gly10').value = '110';
    document.getElementById('gly5').value = '112';
    document.getElementById('bolusInsulin').value = '2.0';
    document.getElementById('activeInsulin').value = '0.5';
}

// Uncomment to enable demo data on load
// window.addEventListener('load', fillDemoData);
