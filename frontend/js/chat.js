const chatBox = document.getElementById("chat-box");
const userInput = document.getElementById("user-input");
const sendButton = document.getElementById("send-button");


// Add a message to the chat
function addMessage(text, sender) {
    const message = document.createElement("div");

    message.classList.add("message");

    if (sender === "user") {
        message.classList.add("user-message");
    } else {
        message.classList.add("bot-message");
    }

    message.textContent = text;

    chatBox.appendChild(message);

    // Scroll to the latest message
    chatBox.scrollTop = chatBox.scrollHeight;

    return message;
}


// Send message
function sendMessage() {

    const message = userInput.value.trim();

    // Do nothing if input is empty
    if (message === "") {
        return;
    }

    // Display user's message
    addMessage(message, "user");

    // Show temporary thinking message
    const thinkingMessage = addMessage("Thinking...", "bot");

    // Disable input while processing
    userInput.disabled = true;
    sendButton.disabled = true;

    // Temporary delay to simulate AI processing
    setTimeout(() => {

        thinkingMessage.textContent =
            "I received your message. Llama connection will be added next.";

        userInput.disabled = false;
        sendButton.disabled = false;

        userInput.focus();

    }, 1000);

    // Clear input
    userInput.value = "";
}


// Send button
sendButton.addEventListener("click", sendMessage);


// Press Enter to send
userInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter") {
        sendMessage();
    }

});